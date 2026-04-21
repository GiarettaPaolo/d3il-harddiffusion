from __future__ import annotations


class BaseLowdimRunner:
    def run(self, policy):
        raise NotImplementedError
