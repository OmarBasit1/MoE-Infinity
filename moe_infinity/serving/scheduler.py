from __future__ import annotations

import logging
from collections import deque
from math import ceil
from typing import Optional, Protocol

logger = logging.getLogger(__name__)

from .batch import SchedulerOutput
from .kv_cache import PagedKVCache
from .sequence import SequenceData, SequenceGroup, SequenceStatus


class CPAwareKVManager(Protocol):
    def predict_prefix_reuse(
        self, request_id: str, token_ids: list[int]
    ) -> float: ...


class Scheduler:
    kv_cache: PagedKVCache
    max_batch_size: int
    max_tokens_per_step: int

    def __init__(
        self,
        kv_cache: PagedKVCache,
        max_batch_size: int = 32,
        max_tokens_per_step: int = 2048,
        scheduling_mode: str = "plain",
        prefill_chunk_size: int = 1024,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError(
                f"max_batch_size must be > 0, got {max_batch_size}"
            )
        if max_tokens_per_step <= 0:
            raise ValueError(
                f"max_tokens_per_step must be > 0, got {max_tokens_per_step}"
            )
        if scheduling_mode not in ("plain", "chunked", "phase_exclusive"):
            raise ValueError(
                f"scheduling_mode must be one of 'plain', 'chunked', "
                f"'phase_exclusive', got {scheduling_mode!r}"
            )
        if prefill_chunk_size <= 0:
            raise ValueError(
                f"prefill_chunk_size must be > 0, got {prefill_chunk_size}"
            )

        self.kv_cache = kv_cache
        self.max_batch_size = max_batch_size
        self.max_tokens_per_step = max_tokens_per_step
        self.scheduling_mode = scheduling_mode
        self.prefill_chunk_size = prefill_chunk_size

        self._waiting: deque[SequenceGroup] = deque()
        self._running: deque[SequenceGroup] = deque()
        self._swapped: deque[SequenceGroup] = deque()

        self._sequence_map: dict[int, SequenceData] = {}
        self._request_map: dict[str, SequenceGroup] = {}
        self._cp_kv_manager: Optional[CPAwareKVManager] = None
        self._active_chunk_group: Optional[SequenceGroup] = None
        # Sequences that were still mid-prefill when preempted: their KV is
        # incomplete, so recovery must re-prefill them instead of resuming
        # decode. Keyed on status at preempt time (not num_computed_tokens,
        # which is engine-owned and absent in scheduler-only usage).
        self._preempted_mid_prefill: set[int] = set()

    def set_cp_kv_manager(self, manager: CPAwareKVManager) -> None:
        self._cp_kv_manager = manager

    def add_request(self, seq_group: SequenceGroup) -> None:
        if seq_group.request_id in self._request_map:
            raise ValueError(
                f"request_id '{seq_group.request_id}' already exists"
            )

        for sequence in seq_group.sequences:
            if sequence.seq_id in self._sequence_map:
                raise ValueError(
                    f"sequence id {sequence.seq_id} already exists"
                )
            if sequence.status is not SequenceStatus.WAITING:
                sequence.set_status(SequenceStatus.WAITING)
            self._sequence_map[sequence.seq_id] = sequence

        self._request_map[seq_group.request_id] = seq_group
        self._waiting.append(seq_group)

    def schedule(self) -> SchedulerOutput:
        output = SchedulerOutput()
        swapped_snapshot = list(self._swapped)
        self._recover_swapped_groups(swapped_snapshot)

        if self._cp_kv_manager is not None and len(self._waiting) > 1:
            scored_waiting = [
                (
                    self._cp_kv_manager.predict_prefix_reuse(
                        group.request_id,
                        self._group_token_ids(group),
                    ),
                    group,
                )
                for group in self._waiting
            ]
            scored_waiting.sort(key=lambda x: x[0], reverse=True)
            self._waiting = deque(group for _, group in scored_waiting)

        if self.scheduling_mode == "chunked":
            scheduled_seqs, scheduled_tokens = self._admit_chunked_prefill(
                output
            )
        else:
            scheduled_seqs, scheduled_tokens = self._admit_whole_prefill(
                output
            )
            if (
                self.scheduling_mode == "phase_exclusive"
                and output.prefill_seq_ids
            ):
                self._reserve_post_step_blocks(output)
                return output

        self._schedule_decodes(output, scheduled_seqs, scheduled_tokens)
        self._reserve_post_step_blocks(output)
        return output

    def _admit_whole_prefill(self, output: SchedulerOutput) -> tuple[int, int]:
        """Admit at most one whole-prompt prefill group (FCFS head-of-queue).

        Shared by "plain" and "phase_exclusive" modes; only their handling of
        the returned output (whether decodes run in the same step) differs.
        """
        scheduled_seqs = 0
        scheduled_tokens = 0
        waiting_blocked = False

        while self._waiting and not waiting_blocked:
            next_group = self._waiting[0]
            next_seqs = [
                sequence
                for sequence in next_group.sequences
                if sequence.status is SequenceStatus.WAITING
            ]

            if not next_seqs:
                _ = self._waiting.popleft()
                continue

            prefill_tokens = sum(
                self._num_prefill_tokens(sequence) for sequence in next_seqs
            )

            if scheduled_seqs + len(next_seqs) > self.max_batch_size:
                break
            if scheduled_tokens + prefill_tokens > self.max_tokens_per_step:
                break

            required_blocks = sum(
                self._required_blocks(sequence) for sequence in next_seqs
            )

            if self.kv_cache.block_allocator.num_free_blocks < required_blocks:
                preempted_seq_ids = self._preempt_oldest_running_group()
                if not preempted_seq_ids:
                    waiting_blocked = True
                    continue
                output.preempted_seq_ids.extend(preempted_seq_ids)

                if (
                    self.kv_cache.block_allocator.num_free_blocks
                    < required_blocks
                ):
                    waiting_blocked = True
                    continue

            _ = self._waiting.popleft()
            self._running.append(next_group)

            for sequence in next_seqs:
                self.kv_cache.allocate_sequence(
                    sequence.seq_id,
                    num_tokens=sequence.prompt_length,
                )
                sequence.set_status(SequenceStatus.PREFILL)
                chunk = self._num_prefill_tokens(sequence)
                output.prefill_seq_ids.append(sequence.seq_id)
                output.prefill_chunk_sizes.append(chunk)

            scheduled_seqs += len(next_seqs)
            scheduled_tokens += prefill_tokens
            output.num_prefill_tokens += prefill_tokens

            # Admit at most one prefill sequence-group per step: keeps the
            # three scheduling modes structurally comparable and avoids
            # packing multiple ragged prefills into one padded batch row.
            break

        return scheduled_seqs, scheduled_tokens

    def _admit_chunked_prefill(
        self, output: SchedulerOutput
    ) -> tuple[int, int]:
        target = self._active_chunk_group
        if target is None:
            while self._waiting:
                candidate = self._waiting[0]
                candidate_seqs = [
                    sequence
                    for sequence in candidate.sequences
                    if sequence.status is SequenceStatus.WAITING
                ]
                if not candidate_seqs:
                    _ = self._waiting.popleft()
                    continue
                target = candidate
                break

        if target is None:
            return 0, 0

        next_seqs = [
            sequence
            for sequence in target.sequences
            if sequence.status
            in (SequenceStatus.WAITING, SequenceStatus.PREFILL)
        ]
        if not next_seqs:
            if target is self._active_chunk_group:
                self._active_chunk_group = None
            return 0, 0

        num_seqs = len(next_seqs)
        prompt_length = next_seqs[0].prompt_length
        num_computed = next_seqs[0].num_computed_tokens
        remaining = prompt_length - num_computed
        if remaining <= 0:
            return 0, 0

        # Reserve budget for in-flight decodes first (vLLM-style decode
        # priority), then let the head-of-queue prefill use what's left.
        decode_candidate_count = sum(
            1
            for group in self._running
            for sequence in group.sequences
            if sequence.status is SequenceStatus.DECODE
        )
        seq_budget = self.max_batch_size - decode_candidate_count
        token_budget = self.max_tokens_per_step - decode_candidate_count
        if seq_budget < num_seqs or token_budget <= 0:
            return 0, 0

        is_first_chunk = num_computed == 0
        if is_first_chunk:
            required_blocks = sum(
                self._required_blocks(sequence) for sequence in next_seqs
            )
            if self.kv_cache.block_allocator.num_free_blocks < required_blocks:
                preempted_seq_ids = self._preempt_oldest_running_group()
                if preempted_seq_ids:
                    output.preempted_seq_ids.extend(preempted_seq_ids)
                if (
                    self.kv_cache.block_allocator.num_free_blocks
                    < required_blocks
                ):
                    return 0, 0

        chunk = min(remaining, self.prefill_chunk_size, token_budget)
        if chunk <= 0:
            return 0, 0

        if is_first_chunk:
            for sequence in next_seqs:
                self.kv_cache.allocate_sequence(
                    sequence.seq_id,
                    num_tokens=sequence.prompt_length,
                )
                sequence.set_status(SequenceStatus.PREFILL)
            if target in self._waiting:
                _ = self._waiting.popleft()
                self._running.append(target)
            self._active_chunk_group = target

        for sequence in next_seqs:
            output.prefill_seq_ids.append(sequence.seq_id)
            output.prefill_chunk_sizes.append(chunk)
        output.num_prefill_tokens += chunk * num_seqs

        if num_computed + chunk >= prompt_length:
            self._active_chunk_group = None

        return num_seqs, chunk * num_seqs

    def _schedule_decodes(
        self,
        output: SchedulerOutput,
        scheduled_seqs: int,
        scheduled_tokens: int,
    ) -> None:
        for group in self._running:
            for sequence in group.sequences:
                if sequence.status is not SequenceStatus.DECODE:
                    continue
                if scheduled_seqs >= self.max_batch_size:
                    return
                if scheduled_tokens >= self.max_tokens_per_step:
                    return

                output.decode_seq_ids.append(sequence.seq_id)
                output.num_decode_tokens += 1
                scheduled_seqs += 1
                scheduled_tokens += 1

    def _reserve_post_step_blocks(self, output: SchedulerOutput) -> None:
        """Ensure post-step append_tokens calls cannot exhaust the allocator.

        Every sequence that emits a token this step gets one lookahead
        slot appended in update_after_step; on a block boundary that
        allocates a fresh block, and BlockAllocator raises when none are
        free — which would kill the engine loop. Guarantee capacity up
        front: swap out the youngest running groups if needed, and as a
        last resort simply don't schedule the needy decodes this step
        (they retry once blocks free up).
        """
        block_size = self.kv_cache.block_size

        prefill_needs = 0
        for seq_id, chunk in zip(
            output.prefill_seq_ids, output.prefill_chunk_sizes
        ):
            sequence = self._sequence_map.get(seq_id)
            if sequence is None:
                continue
            finishes = (
                sequence.num_computed_tokens + chunk
                >= sequence.prompt_length
            )
            if finishes and sequence.prompt_length % block_size == 0:
                prefill_needs += 1

        needy_decodes: list[int] = []
        for seq_id in output.decode_seq_ids:
            sequence = self._sequence_map.get(seq_id)
            if (
                sequence is not None
                and sequence.num_computed_tokens % block_size == 0
            ):
                needy_decodes.append(seq_id)

        def free_blocks() -> int:
            return self.kv_cache.block_allocator.num_free_blocks

        if prefill_needs + len(needy_decodes) <= free_blocks():
            return

        prefill_seq_ids = set(output.prefill_seq_ids)
        while prefill_needs + len(needy_decodes) > free_blocks():
            preempted = self._preempt_youngest_running_group(
                exclude_seq_ids=prefill_seq_ids
            )
            if not preempted:
                break
            output.preempted_seq_ids.extend(preempted)
            preempted_set = set(preempted)
            removed = [
                seq_id
                for seq_id in output.decode_seq_ids
                if seq_id in preempted_set
            ]
            if removed:
                output.decode_seq_ids = [
                    seq_id
                    for seq_id in output.decode_seq_ids
                    if seq_id not in preempted_set
                ]
                output.num_decode_tokens -= len(removed)
                needy_decodes = [
                    seq_id
                    for seq_id in needy_decodes
                    if seq_id not in preempted_set
                ]

        while prefill_needs + len(needy_decodes) > free_blocks() and (
            needy_decodes
        ):
            victim = needy_decodes.pop()
            output.decode_seq_ids.remove(victim)
            output.num_decode_tokens -= 1

    def _preempt_youngest_running_group(
        self, exclude_seq_ids: set[int]
    ) -> list[int]:
        """Swap out the most recently admitted eligible running group.

        Skips groups that are contributing prefill work this step and
        groups still mid-prefill (their recovery path assumes completed
        prefill). Youngest-first minimizes wasted work relative to
        evicting the head-of-line group that is closest to finishing.
        """
        for idx in range(len(self._running) - 1, -1, -1):
            group = self._running[idx]
            if any(
                sequence.seq_id in exclude_seq_ids
                for sequence in group.sequences
            ):
                continue
            if any(
                sequence.status is SequenceStatus.PREFILL
                for sequence in group.sequences
            ):
                continue

            preempted_seq_ids: list[int] = []
            for sequence in group.sequences:
                if sequence.status is not SequenceStatus.DECODE:
                    continue
                try:
                    self.kv_cache.swap_out(sequence.seq_id)
                except KeyError:
                    pass
                self.kv_cache.free_gpu_blocks(sequence.seq_id)
                sequence.set_status(SequenceStatus.SWAPPED)
                preempted_seq_ids.append(sequence.seq_id)

            if preempted_seq_ids:
                del self._running[idx]
                self._swapped.append(group)
                return preempted_seq_ids

        return []

    def _group_of(self, seq_id: int) -> Optional[SequenceGroup]:
        for group in self._request_map.values():
            if any(
                sequence.seq_id == seq_id for sequence in group.sequences
            ):
                return group
        return None

    def update_after_step(
        self,
        completed_seq_ids: list[int],
        new_decode_seq_ids: list[int],
    ) -> None:
        completed = set(completed_seq_ids)

        for seq_id in dict.fromkeys(new_decode_seq_ids):
            sequence = self._sequence_map.get(seq_id)
            if sequence is None or seq_id in completed:
                continue

            if sequence.status is SequenceStatus.PREFILL:
                sequence.set_status(SequenceStatus.DECODE)

            if sequence.status is SequenceStatus.DECODE:
                try:
                    self.kv_cache.append_tokens(seq_id, num_new_tokens=1)
                except KeyError:
                    pass
                except RuntimeError:
                    # Allocator exhausted despite the scheduling-time
                    # reservation (possible when swap-in consumed blocks
                    # this step). Free capacity by swapping out another
                    # group and retry; if nothing can be freed, the
                    # cache genuinely cannot hold even this one
                    # sequence, so fail loudly.
                    own_group = self._group_of(seq_id)
                    own_ids = (
                        {s.seq_id for s in own_group.sequences}
                        if own_group is not None
                        else {seq_id}
                    )
                    if self._preempt_youngest_running_group(
                        exclude_seq_ids=own_ids
                    ):
                        self.kv_cache.append_tokens(seq_id, num_new_tokens=1)
                    else:
                        raise

        for seq_id in completed:
            sequence = self._sequence_map.get(seq_id)
            if sequence is None:
                continue

            if sequence.status in (
                SequenceStatus.WAITING,
                SequenceStatus.PREFILL,
                SequenceStatus.DECODE,
                SequenceStatus.SWAPPED,
            ):
                sequence.set_status(SequenceStatus.FINISHED)
            self.kv_cache.free_sequence(seq_id)

        self._prune_finished_and_cancelled_requests()

    def abort_request(self, request_id: str) -> None:
        group = self._request_map.get(request_id)
        if group is None:
            return

        for sequence in group.sequences:
            if sequence.status not in (
                SequenceStatus.FINISHED,
                SequenceStatus.CANCELLED,
            ):
                sequence.set_status(SequenceStatus.CANCELLED)
            self.kv_cache.free_sequence(sequence.seq_id)

        self._waiting = deque(
            queued
            for queued in self._waiting
            if queued.request_id != request_id
        )
        self._running = deque(
            queued
            for queued in self._running
            if queued.request_id != request_id
        )
        self._swapped = deque(
            queued
            for queued in self._swapped
            if queued.request_id != request_id
        )

        if self._active_chunk_group is group:
            self._active_chunk_group = None

        self._drop_request_metadata(group)
        self._prune_finished_and_cancelled_requests()

    def has_work(self) -> bool:
        return bool(self._waiting or self._running)

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    def get_running_seq_ids(self) -> list[int]:
        running_seq_ids: list[int] = []
        for group in self._running:
            for sequence in group.sequences:
                if sequence.status in (
                    SequenceStatus.PREFILL,
                    SequenceStatus.DECODE,
                ):
                    running_seq_ids.append(sequence.seq_id)
        return running_seq_ids

    def _preempt_oldest_running_group(self) -> list[int]:
        while self._running:
            group = self._running.popleft()
            preempted_seq_ids: list[int] = []

            for sequence in group.sequences:
                if sequence.status not in (
                    SequenceStatus.PREFILL,
                    SequenceStatus.DECODE,
                ):
                    continue

                if sequence.status is SequenceStatus.PREFILL:
                    self._preempted_mid_prefill.add(sequence.seq_id)
                try:
                    self.kv_cache.swap_out(sequence.seq_id)
                except KeyError:
                    pass
                self.kv_cache.free_gpu_blocks(sequence.seq_id)
                sequence.set_status(SequenceStatus.SWAPPED)
                preempted_seq_ids.append(sequence.seq_id)

            if preempted_seq_ids:
                self._swapped.append(group)
                return preempted_seq_ids

        return []

    def _recover_swapped_groups(
        self, swapped_groups: list[SequenceGroup]
    ) -> None:
        if self.kv_cache.block_allocator.num_free_blocks <= 0:
            return

        for group in swapped_groups:
            if group not in self._swapped:
                continue

            swapped_sequences = [
                sequence
                for sequence in group.sequences
                if sequence.status is SequenceStatus.SWAPPED
            ]
            if not swapped_sequences:
                _ = self._swapped.remove(group)
                continue

            recovered = True
            for sequence in swapped_sequences:
                try:
                    self.kv_cache.swap_in(sequence.seq_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "swap_in failed for seq_id=%s: %s",
                        sequence.seq_id,
                        exc,
                    )
                    recovered = False
                    break

            if not recovered:
                continue

            for sequence in swapped_sequences:
                if sequence.seq_id in self._preempted_mid_prefill:
                    # A sequence preempted mid-prefill has no complete KV
                    # to resume decoding from; recovering it as DECODE
                    # would attend over never-written positions. Reset it
                    # for a full re-prefill instead. (Preemption excludes
                    # mid-prefill groups, so this is defensive.)
                    self._preempted_mid_prefill.discard(sequence.seq_id)
                    self.kv_cache.free_sequence(sequence.seq_id)
                    sequence.num_computed_tokens = 0
                    sequence.set_status(SequenceStatus.WAITING)
                else:
                    sequence.set_status(SequenceStatus.DECODE)

            _ = self._swapped.remove(group)
            if any(
                sequence.status is SequenceStatus.WAITING
                for sequence in group.sequences
            ):
                self._waiting.appendleft(group)
            else:
                self._running.appendleft(group)

    def _prune_finished_and_cancelled_requests(self) -> None:
        active_requests: dict[str, SequenceGroup] = {}
        finished_groups: list[SequenceGroup] = []

        for group in list(self._request_map.values()):
            has_active = False
            for sequence in group.sequences:
                if sequence.status not in (
                    SequenceStatus.FINISHED,
                    SequenceStatus.CANCELLED,
                ):
                    has_active = True
                    break

            if has_active:
                active_requests[group.request_id] = group
            else:
                finished_groups.append(group)

        for group in finished_groups:
            self._drop_request_metadata(group)

        self._request_map = active_requests
        self._waiting = deque(
            group
            for group in self._waiting
            if group.request_id in self._request_map
        )
        self._running = deque(
            group
            for group in self._running
            if group.request_id in self._request_map
        )
        self._swapped = deque(
            group
            for group in self._swapped
            if group.request_id in self._request_map
        )

    def _drop_request_metadata(self, group: SequenceGroup) -> None:
        _ = self._request_map.pop(group.request_id, None)
        for sequence in group.sequences:
            _ = self._sequence_map.pop(sequence.seq_id, None)
            self._preempted_mid_prefill.discard(sequence.seq_id)

    def _required_blocks(self, sequence: SequenceData) -> int:
        if sequence.prompt_length == 0:
            return 0
        return ceil(sequence.prompt_length / self.kv_cache.block_size)

    @staticmethod
    def _num_prefill_tokens(sequence: SequenceData) -> int:
        return max(0, sequence.prompt_length - sequence.num_computed_tokens)

    @staticmethod
    def _group_token_ids(group: SequenceGroup) -> list[int]:
        token_ids: list[int] = []
        for sequence in group.sequences:
            token_ids.extend(sequence.prompt_token_ids)
        return token_ids


RequestScheduler = Scheduler


__all__ = ["Scheduler", "RequestScheduler"]
