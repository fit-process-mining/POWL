from collections import defaultdict
from itertools import combinations, product

from pm4py.objects.petri_net.obj import Marking, PetriNet

from powl.conversion.utils.pn_reduction import add_arc_from_to
from powl.objects.tagged_powl.activity import Activity
from powl.objects.tagged_powl.builders import loop, silent_activity, xor
from powl.objects.tagged_powl.choice_graph import ChoiceGraph
from powl.objects.tagged_powl.partial_order import PartialOrder
from powl.objects.oc_powl import ComplexModel, LeafNode, ObjectCentricPOWL


def generate_xor(children):
    if len(children) == 1:
        return children[0]
    return xor(children)


def generate_flower_model(children):
    xor = generate_xor(children)
    return loop(silent_activity(), xor)


def clone_workflow_net(
    net: PetriNet,
    im: Marking,
    fm: Marking,
    name_suffix: str = "_copy",
    label_delimiter: str = "<|>",
    original_labels: dict[str, str] | None = None,
):
    """
    Create a deep copy of a Petri net and its initial/final markings.
    - Appends `name_suffix` to place/transition names.
    - Restore generated labels explicitly, falling back to delimiter-based
      decoding for callers without a variant mapping.
    """
    mapping = {}

    new_net = PetriNet(f"{net.name}{name_suffix}")

    for place in net.places:
        new_place = PetriNet.Place(f"{place.name}{name_suffix}")
        new_net.places.add(new_place)
        mapping[place] = new_place

    for t in net.transitions:
        label = t.label
        if original_labels is not None:
            label = original_labels.get(label, label)
        elif label and label_delimiter in label:
            label = label.split(label_delimiter, 1)[0].strip()
        new_t = PetriNet.Transition(name=f"{t.name}{name_suffix}", label=label)
        new_net.transitions.add(new_t)
        mapping[t] = new_t

    for arc in net.arcs:
        add_arc_from_to(mapping[arc.source], mapping[arc.target], new_net)

    new_im = Marking({mapping[p]: im[p] for p in im})
    new_fm = Marking({mapping[p]: fm[p] for p in fm})

    return new_net, new_im, new_fm


# def _project_complex_graph_global_abstraction_of_diverging(oc_powl, object_type, related_activities, diverging, div_activities, div_edges):
#     div_subtree = generate_flower_model(
#         [Activity(label=a) for a in div_activities]
#     )
#     non_diverging = [
#         i
#         for i in range(len(oc_powl.oc_children))
#         if oc_powl.oc_children[i].get_activities() & related_activities
#            and i not in diverging
#     ]
#     if len(non_diverging) > 0:
#         mapping = {
#             oc_powl.flat_model.children[i]: (
#                 project_oc_powl(
#                     oc_powl.oc_children[i], object_type, div_edges
#                 )
#                 if i in non_diverging
#                 else Activity(label=None)
#             )
#             for i in range(len(oc_powl.oc_children))
#         }
#         non_div_subtree = oc_powl.flat_model.map_nodes(mapping)
#         return PartialOrder([non_div_subtree, div_subtree])
#     else:
#         return div_subtree


def _project_complex_graph_local_abstraction_of_diverging(oc_powl, object_type, related_activities, diverging,
                                                          div_edges):
    parts = _partition_children(
        oc_powl, diverging, related_activities, div_edges
    )

    mapping = {}

    processed_ids = set()
    for group in parts:
        div_children = [
            Activity(a)
            for i in group
            for a in oc_powl.oc_children[i].get_activities()
                     & related_activities
        ]
        flower = generate_flower_model(div_children)
        for i in group:
            processed_ids.add(i)
            mapping[oc_powl.flat_model.children[i]] = flower

    for i in range(len(oc_powl.oc_children)):
        if i in processed_ids:
            continue
        mapping[oc_powl.flat_model.children[i]] = project_oc_powl(
            oc_powl.oc_children[i], object_type, div_edges
        )

    model = oc_powl.flat_model
    if isinstance(model, PartialOrder) and len(parts) < len(diverging):
        # An order between individual children need not hold for their entire
        # flowers. For example, a < x and y < b must not imply a < b when
        # x and y share a flower.
        groups = defaultdict(list)
        for child, image in mapping.items():
            groups[image].append(child)
        order = model.get_transitive_closure()
        return PartialOrder(
            nodes=groups,
            edges=[
                (left, right)
                for left, right in product(groups, repeat=2)
                if left is not right and all(
                    order.has_edge(u, v) for u, v in product(groups[left], groups[right])
                )
            ],
            min_freq=model.min_freq,
            max_freq=model.max_freq,
        )
    return model.map_nodes(mapping)


def _project_complex_graph(oc_powl, object_type, related_activities, div_edges) -> PartialOrder | ChoiceGraph:

    # A child (submodel) is ONLY considered diverging iff
    # (1) it has at least one relevant activity, and
    # (ii) EVERY relevant activity is marked as "diverging"
    diverging = [
        i
        for i in range(len(oc_powl.oc_children))
        if oc_powl.oc_children[i].get_activities() & related_activities
           and all(
            object_type in oc_powl.get_type_information()[(a, "div")]
            for a in oc_powl.oc_children[i].get_activities() & related_activities
        )
    ]

    div_activities = set(
        sum(
            [
                list(
                    oc_powl.oc_children[i].get_activities() & related_activities
                )
                for i in diverging
            ],
            [],
        )
    )
    div_activities = {a for a in div_activities if a != ""}

    if div_activities:

        return _project_complex_graph_local_abstraction_of_diverging(oc_powl, object_type, related_activities,
                                                                     diverging, div_edges)

    else:
        mapping = {
            oc_powl.flat_model.children[i]: project_oc_powl(
                oc_powl.oc_children[i], object_type, div_edges
            )
            for i in range(len(oc_powl.oc_children))
        }
        return oc_powl.flat_model.map_nodes(mapping)


def project_oc_powl(oc_powl: ObjectCentricPOWL, object_type, div_edges):

    if isinstance(oc_powl, LeafNode):
        if oc_powl.activity == "" or object_type not in oc_powl.related:
            return Activity(label=None)
        activity = oc_powl.activity
        if object_type in oc_powl.get_type_information()[(activity, "div")]:
            return generate_flower_model([Activity(label=activity)])
        return oc_powl.flat_model.clone()

    assert isinstance(oc_powl, ComplexModel)
    related_activities = set(
        [
            a
            for a in oc_powl.get_activities()
            if object_type in oc_powl.get_type_information()[(a, "rel")] and a != ""
        ]
    )

    if not related_activities:
        return Activity(label=None)

    if all(
        object_type in oc_powl.get_type_information()[(a, "div")]
        for a in related_activities
    ):
        # If all related activities diverge, then the entire subtree is replaced by one flower model
        return generate_flower_model([Activity(label=a) for a in related_activities])


    if isinstance(oc_powl.flat_model, PartialOrder) or isinstance(oc_powl.flat_model, ChoiceGraph):
        return _project_complex_graph(oc_powl, object_type, related_activities, div_edges)

    else:
        raise NotImplementedError


def _partition_children(oc_powl, diverging, related_activities, div_edges):
    """
    - diverging: A child (submodel) is diverging iff EVERY relevant activity is marked as "diverging"
    - div_edges: DFG edges (that were removed) where both activities are marked as diverging

    This function merges "diverging" children whenever div_edges contains AT LEAST ONE edge connecting their activities
    """

    edges = [tuple(edge) for edge in div_edges]

    parts = [{i} for i in diverging]

    def find_group(a):
        for g in parts:
            for i in g:
                if a in oc_powl.oc_children[i].get_activities():
                    return g
        return None

    for u, v in edges:
        if u in related_activities and v in related_activities:
            gu = find_group(u)
            gv = find_group(v)
            if gu is None or gv is None:
                continue
            if gu is gv:
                continue
            gu |= gv
            parts.remove(gv)

    return parts


def handle_deficiency(oc_powl: ObjectCentricPOWL, reserved=None):
    """
    Resolve deficient activities by expanding one ambiguous leaf into an XOR over
    all concrete object-type combinations it may involve.

    Idea:
    - related    = all object types associated with the activity
    - deficient  = object types whose presence is optional / uncertain
    - stable     = related - deficient         -> always present
    - variable   = related ∩ deficient         -> may or may not be present

    Example for an activity 'a':
      related   = {order, item, invoice}
      deficient = {item, invoice}
      =>
      stable    = {order}
      variants  = {order},
                  {order, item},
                  {order, invoice},
                  {order, item, invoice}

    The original leaf is then replaced by an XOR over these explicit variants.
    """

    if reserved is None:
        reserved = oc_powl.get_activities()

    if isinstance(oc_powl, LeafNode):
        optional = sorted(oc_powl.related & oc_powl.deficient)
        if not optional:
            return oc_powl, {}

        stable = oc_powl.related - oc_powl.deficient
        mapping = {}
        original_labels = {}
        for n in range(len(optional) + 1):
            for subset in combinations(optional, n):
                ots = stable.union(subset)
                if not ots:
                    # An empty synchronization domain is a local skip.
                    transition = silent_activity()
                else:
                    label = f"{oc_powl.activity}<|>{sorted(ots)}"
                    while label in reserved:
                        label += "<|>"
                    reserved.add(label)
                    original_labels[label] = oc_powl.activity
                    transition = Activity(label)
                mapping[transition] = LeafNode(
                    transition=transition,
                    related=ots,
                    convergent=oc_powl.convergent & ots,
                    deficient=set(),
                    divergent=oc_powl.divergent & ots,
                )
        # Each iteration chooses its own participation set.
        flat_model = xor(
            mapping, min_freq=oc_powl.flat_model.min_freq, max_freq=oc_powl.flat_model.max_freq
        )
        return ComplexModel(flat_model, mapping), original_labels

    assert isinstance(oc_powl, ComplexModel)
    sub_results = [handle_deficiency(sub, reserved) for sub in oc_powl.oc_children]
    flat_children = [child[0].flat_model for child in sub_results]
    flat_to_oc_mapping = {
        flat_children[i]: sub_results[i][0] for i in range(len(sub_results))
    }
    old_flat_to_new_flat_mapping = {
        oc_powl.flat_model.children[i]: flat_children[i]
        for i in range(len(oc_powl.flat_model.children))
    }

    flat_model = oc_powl.flat_model

    if isinstance(flat_model, PartialOrder) or isinstance(flat_model, ChoiceGraph):
        new_flat_model = flat_model.map_nodes(old_flat_to_new_flat_mapping)
    else:
        raise NotImplementedError

    original_labels = {key: value for _, labels in sub_results for key, value in labels.items()}
    return ComplexModel(new_flat_model, flat_to_oc_mapping), original_labels


def _lift_neighbors(edges, related, original_labels):
    """Connect all participating variants of each pair of divergent activities."""
    variants = defaultdict(set)
    for label in related:
        variants[original_labels.get(label, label)].add(label)
    return {
        frozenset(pair)
        for a, b in edges
        for pair in product(variants[a], variants[b])
    }


def convert_ocpowl_to_ocpn(oc_powl: ObjectCentricPOWL, divergence_matrices):

    assert isinstance(oc_powl, ObjectCentricPOWL)
    nets = {}
    nets_duplicates = {}

    convergent_activities = {}
    activities = set()
    # Expand activities that are marked as deficient into several alternative variants (XORs) based on subsets of object types.
    oc_powl, original_labels = handle_deficiency(oc_powl)
    info = oc_powl.get_type_information()

    for ot in oc_powl.get_object_types():
        related = {a for a in oc_powl.get_activities() if ot in info[a, "rel"]}
        neighbors = _lift_neighbors(divergence_matrices[ot], related, original_labels)
        powl_model = project_oc_powl(oc_powl, ot, neighbors)
        powl_model = powl_model.normalize()
        from powl.conversion.converter import apply as to_pn

        net, im, fm = to_pn(powl_model)
        nets[ot] = net, im, fm
        nets_duplicates[ot] = clone_workflow_net(net, im, fm, original_labels=original_labels)
        activities.update(related)
        convergent_activities[ot] = {
            a: ot in info[a, "con"] for a in oc_powl.get_activities()
        }

    ocpn = {
        "activities": activities,
        "object_types": nets.keys(),
        "petri_nets": nets,
        "petri_nets_with_duplicates": nets_duplicates,
        "double_arcs_on_activity": convergent_activities,
        "tbr_results": {},
    }

    return ocpn
