from __future__ import annotations

from typing import Any

import torch
from ase import Atoms
from ase.io import read

from nequip.data import AtomicDataDict, from_ase
from nequip.data.transforms import ChemicalSpeciesToAtomTypeMapper, NeighborListTransform
from nequip.model import ModelFromPackage
from nequip.nn._graph_mixin import SequentialGraphNetwork
from nequip.nn.graph_model import GraphModel
from nequip.nn.misc import SaveForOutput

from torch_graph import TorchGraph


#############################################
# Load the trained foundation model
#############################################
def get_allegro_model_transforms(
    model_path: str,
    device: torch.device,
    use_model_type_names: bool = True,
) -> tuple[GraphModel, list[Any]]:
    """Load the Allegro model and prepare transformation steps for ASE inputs.

    Args:
        model_path: Path to the serialized Allegro model package.
        device: Target PyTorch device used for inference.
        use_model_type_names: If True, include the model's atom type names in the
            chemical-species mapper.

    Returns:
        A tuple with the loaded graph model and the transform list used to convert
        structures into model-ready graph data.
    """
    model = ModelFromPackage(model_path)
    graph_model = model['sole_model']

    model_type_names_str = graph_model.metadata.get('type_names', '')
    model_type_names = model_type_names_str.split(' ') if model_type_names_str else []

    force_stress_wrapper = graph_model.model
    sequential_net = force_stress_wrapper.func

    modified_modules: dict[str, Any] = {}
    saved_layer_names: list[str] = []
    for name, module in sequential_net.named_children():
        #print(name)
        modified_modules[name] = module
        #if name == "edge_readout":
        #   break
        if name == "per_type_energy_scale_shift":
            break
        # Determine if we should save this layer
        should_save = False
        if should_save:
            save_module = SaveForOutput(
                field=AtomicDataDict.NODE_FEATURES_KEY,
                out_field=f"saved_{name}_embeddings",
                irreps_in=module.irreps_out,
            )
            modified_modules[f"save_{name}"] = save_module
            saved_layer_names.append(f"saved_{name}_embeddings")

    # Rebuild model
    model = GraphModel(SequentialGraphNetwork(modified_modules))
    model = model.to(device)
    model.eval()

    transforms: list[Any] = [
        ChemicalSpeciesToAtomTypeMapper(model_type_names) if use_model_type_names else ChemicalSpeciesToAtomTypeMapper([]),
        NeighborListTransform(r_max=7),
    ]

    return model, transforms


def transform_ase_atoms(
    structure_path: str,
    transforms: list[Any],
    device: torch.device,
) -> tuple[Atoms, Any]:
    """Read a structure and apply the configured NequIP transforms.

    Args:
        structure_path: File path to the ASE-readable structure.
        transforms: Sequence of transform functions applied to the atomic data.
        device: Device to which the transformed data should be moved.

    Returns:
        The original ASE atoms object and the transformed atomic data container.
    """
    ase_atoms = read(structure_path)
    data = from_ase(ase_atoms)

    for transform in transforms:
        data = transform(data)
    data = AtomicDataDict.to_(data, device)

    return ase_atoms, data


def reverse_edge_ids(edge_index: torch.Tensor, edge_cell_shift: torch.Tensor) -> torch.Tensor:
    """Find, for every edge, the index of its reverse edge.

    The reverse of edge ``(src, dst, shift)`` is ``(dst, src, -shift)``.

    Args:
        edge_index: Edge indices of shape ``[2, # edges]``.
        edge_cell_shift: Periodic cell shifts of shape ``[# edges, 3]``.

    Returns:
        A tensor of shape ``[# edges]`` with the index of each edge's reverse edge.

    Raises:
        ValueError: If some edge has no reverse edge in the graph.
    """
    src, dst = edge_index
    shift = edge_cell_shift.round().to(dtype=torch.long)
    num_edges = src.shape[0]

    forward_keys = torch.cat((src[:, None], dst[:, None], shift), dim=1)
    reverse_keys = torch.cat((dst[:, None], src[:, None], -shift), dim=1)

    # Give every distinct (src, dst, shift) key an id, then look up reverse keys.
    unique_keys, key_ids = torch.unique(
        torch.cat((forward_keys, reverse_keys), dim=0), dim=0, return_inverse=True
    )
    forward_ids, reverse_ids = key_ids[:num_edges], key_ids[num_edges:]

    edge_of_key = torch.full(
        (unique_keys.shape[0],), -1, dtype=torch.long, device=edge_index.device
    )
    edge_of_key[forward_ids] = torch.arange(num_edges, device=edge_index.device)
    reverse = edge_of_key[reverse_ids]

    if (reverse < 0).any():
        raise ValueError(f"{int((reverse < 0).sum())} edges have no reverse edge.")
    return reverse


def create_torch_graph(ase_atoms: Atoms, output: dict[str, Any]) -> TorchGraph:
    """Build a Torch graph from a model output dictionary.

    Args:
        ase_atoms: ASE structure used to determine the graph node count.
        output: Dictionary containing node and edge attributes returned by the
            Allegro model.

    Returns:
        A graph populated with the model's node and edge feature tensors. The
        ``sym_edge_features`` and ``sym_edge_energy`` entries hold the average
        of each edge's value and its reverse edge's value, so that
        ``i -> j`` and ``j -> i`` have the same value.
    """
    edge_index = output["edge_index"].to(dtype=torch.long)
    src, dst = edge_index
    reverse = reverse_edge_ids(edge_index, output["edge_cell_shift"])
    return TorchGraph(
        num_nodes=len(ase_atoms),
        src=src,
        dst=dst,
        ndata={
            "pos": output["pos"],
            "atomic_energy": output["atomic_energy"],
            "atom_types": output["atom_types"],
        },
        edata={
            "edge_cell_shift": output["edge_cell_shift"],
            "edge_vectors": output["edge_vectors"],
            "edge_lengths": output["edge_lengths"],
            "normed_edge_lengths": output["normed_edge_lengths"],
            "edge_features": output["edge_features"],
            "edge_energy": output["edge_energy"],
            "sym_edge_features": (output["edge_features"] + output["edge_features"][reverse]) / 2,
            "sym_edge_energy": (output["edge_energy"] + output["edge_energy"][reverse]) / 2,
        },
    )


def intersect_graphs(
    g1: TorchGraph,
    g2: TorchGraph,
    edge_key: str,
) -> TorchGraph:
    """Create a graph containing the edge intersection between two Torch graphs.

    Args:
        g1: Reference graph whose edges are used to define the match set.
        g2: Graph whose edges are filtered to only those matching ``g1``.
        edge_key: Edge attribute used as the matching key.

    Returns:
        A new graph containing the matched edges from ``g2`` and the associated
        node and edge features from both input graphs.
    """
    src1, dst1 = g1.src, g1.dst
    src2, dst2 = g2.src, g2.dst

    key1 = g1.edata[edge_key]
    key2 = g2.edata[edge_key]

    # Map:
    # (source, destination, edge_key_vector) -> G1 edge ID
    g1_edge_map = {
        (int(s), int(d), tuple(k.tolist())): i
        for i, (s, d, k) in enumerate(zip(src1, dst1, key1))
    }

    g2_keep = []
    g1_matching_ids = []

    for i, (s, d, k) in enumerate(zip(src2, dst2, key2)):

        lookup = (
            int(s),
            int(d),
            tuple(k.tolist())
        )

        if lookup in g1_edge_map:
            g2_keep.append(i)
            g1_matching_ids.append(g1_edge_map[lookup])

    g2_keep = torch.tensor(
        g2_keep,
        dtype=torch.long,
        device=g2.device,
    )

    g1_matching_ids = torch.tensor(
        g1_matching_ids,
        dtype=torch.long,
        device=g1.device,
    )

    return TorchGraph(
        num_nodes=g2.num_nodes,
        src=src2[g2_keep],
        dst=dst2[g2_keep],
        ndata={
            **{f"g2_{name}": feat for name, feat in g2.ndata.items()},
            **{f"g1_{name}": feat for name, feat in g1.ndata.items()},
        },
        edata={
            **{f"g2_{name}": feat[g2_keep] for name, feat in g2.edata.items()},
            **{
                f"g1_{name}": feat[g1_matching_ids]
                for name, feat in g1.edata.items()
            },
        },
    )
