
# -*- coding: utf-8 -*-
"""
序列经验回放（用于 n-step 目标）
"""
import random
from typing import List
from dataclasses import dataclass

@dataclass
class Transition:
    s: object
    E_t: set
    r: float
    s_next: object
    done: bool

class ReplaySeq:
    def __init__(self, capacity:int=100_000):
        self.buf: List[Transition]=[]
        self.cap=capacity; self.idx=0

    def add(self, tr:Transition):
        if len(self.buf) < self.cap:
            self.buf.append(tr)
        else:
            self.buf[self.idx] = tr
            self.idx = (self.idx+1) % self.cap

    def sample_sequences(self, batch:int, n:int) -> List[List[Transition]]:
        if n < 1 or batch < 1:
            raise ValueError("Positive batch and n-step lengths required")
        # Physical ring-buffer order is not temporal order once capacity is reached.
        ordered = (self.buf[self.idx:] + self.buf[:self.idx]) if len(self.buf) == self.cap else self.buf
        sequences = []
        for i in range(len(ordered)):
            seq = []
            for tr in ordered[i:i+n]:
                seq.append(tr)
                if tr.done:
                    break
            if len(seq) == n or (seq and seq[-1].done):
                sequences.append(seq)
        if not sequences:
            raise ValueError("No complete n-step or terminal sequence in replay")
        return [random.choice(sequences) for _ in range(batch)]
