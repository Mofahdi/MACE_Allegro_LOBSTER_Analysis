from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class TorchGraph:
    """Directed graph stored as Torch tensors, following ALIGNN's graph API."""

    num_nodes: int
    src: torch.Tensor
    dst: torch.Tensor
    ndata: dict[str, torch.Tensor] = field(default_factory=dict)
    edata: dict[str, torch.Tensor] = field(default_factory=dict)
    batch_num_nodes: torch.Tensor | None = None
    batch_num_edges: torch.Tensor | None = None

    @property
    def num_edges(self) -> int:
        """Return the number of directed edges."""
        return int(self.src.shape[0])

    @property
    def device(self) -> torch.device:
        """Return the device of the graph's edge indices."""
        return self.src.device

    @property
    def batch_size(self) -> int:
        """Return the number of component graphs."""
        if self.batch_num_nodes is None:
            return 1
        return int(self.batch_num_nodes.shape[0])

    @property
    def node_batch_id(self) -> torch.Tensor:
        """Map each node to its component graph."""
        if self.batch_num_nodes is None:
            return torch.zeros(self.num_nodes, dtype=torch.long, device=self.device)
        return torch.repeat_interleave(
            torch.arange(self.batch_size, device=self.device),
            self.batch_num_nodes,
        )

    @property
    def edge_batch_id(self) -> torch.Tensor:
        """Map each edge to its component graph."""
        if self.batch_num_edges is None:
            return torch.zeros(self.num_edges, dtype=torch.long, device=self.device)
        return torch.repeat_interleave(
            torch.arange(self.batch_size, device=self.device),
            self.batch_num_edges,
        )

    def to(self, device: torch.device | str) -> TorchGraph:
        """Return a copy of the graph moved to ``device``."""
        return TorchGraph(
            num_nodes=self.num_nodes,
            src=self.src.to(device),
            dst=self.dst.to(device),
            ndata={key: value.to(device) for key, value in self.ndata.items()},
            edata={key: value.to(device) for key, value in self.edata.items()},
            batch_num_nodes=(
                self.batch_num_nodes.to(device)
                if self.batch_num_nodes is not None
                else None
            ),
            batch_num_edges=(
                self.batch_num_edges.to(device)
                if self.batch_num_edges is not None
                else None
            ),
        )
