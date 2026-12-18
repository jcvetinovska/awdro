import numpy as np

def build_reference_tree(
    reference_model,
    trading_times,
    discretization,
    state_space,
):
    """Build a finite branching approximation of the reference process.

    Starting from the model's initial state, generate a fixed number of
    successor states from every nonterminal node using the model's
    conditional sampler, ``step(state, dt, rng)``.

    Settings
    --------
    discretization["seed"] : int or None
        Seed for the NumPy random-number generator.
    discretization["reference_branches"] : int
        Positive number of children generated for each nonterminal node.
    trading_times : array-like
        Validated trading dates, starting at zero and strictly increasing.

    Returns
    -------
    nodes : list of dict
        Each node's position in the list is its unique identifier.
        Node zero is the initial node. Each dictionary contains:

        state : numpy.ndarray, shape (2,)
            Stock price and variance at this node.
        time_index : int
            Index of the node's date in ``trading_times``.
        children : list of int
            Identifiers of the node's immediate successors.
        probabilities : numpy.ndarray
            Conditional probabilities of the children, in the same
            order as ``children``. These are not unconditional node
            probabilities.

        Terminal nodes have empty children and probability arrays.

    Notes
    -----
    Each child receives conditional probability 1 / reference_branches.
    This defines a conditional Monte Carlo approximation of the model;
    it does not give exact probabilities for the sampled continuous states.

    Build this structure once and reuse it throughout the optimization
    over the transport multiplier.

    With B branches and T intervals, the number of nodes is
    1 + B + B**2 + ... + B**T, so begin with a short time horizon.
    """
    # reference_branches: one int for every step, or one int per step,
    # e.g. (3, 2, 2) -> incomplete at the first step, binary afterwards.
    branches_setting = discretization["reference_branches"]
    n_steps = len(trading_times) - 1
    if isinstance(branches_setting, (list, tuple, np.ndarray)):
        branches_per_step = list(branches_setting)
        if len(branches_per_step) < n_steps:
            raise ValueError(
                "reference_branches needs one entry per trading step."
            )
        branches_per_step = branches_per_step[:n_steps]
    else:
        branches_per_step = [branches_setting] * n_steps

    for b in branches_per_step:
        if (
            isinstance(b, (bool, np.bool_))
            or not isinstance(b, (int, np.integer))
            or b <= 0
        ):
            raise ValueError(
                "reference_branches must be positive integers."
            )

    rng = np.random.default_rng(discretization["seed"])

    initial_state = np.asarray(
        [reference_model.s0, reference_model.v0],
        dtype=float,
    )

    # A node's index in this list is its ID. The root therefore has ID 0.
    nodes = [{
        "state": initial_state,
        "time_index": 0,
        "children": [],
        "probabilities": np.array([], dtype=float),
    }]

    # Track the IDs at the current date, rather than looping over a list
    # that we are simultaneously extending.
    current_level = [0]

    for t in range(len(trading_times) - 1):
        dt = trading_times[t + 1] - trading_times[t]
        n_child_nodes = int(branches_per_step[t])
        next_level = []

        for parent_id in current_level:
            parent = nodes[parent_id]

            # Every child starts from the same parent state. The model
            # supplies independent conditional draws for these rows.
            starting_states = np.tile(
                parent["state"],
                (n_child_nodes, 1),
            )
            if discretization.get("branching", "sample") == "quadrature":
                # Deterministic, arbitrage-free children:
                # 2 branches -> complete tree, >= 3 -> incomplete.
                next_states = np.asarray(
                    reference_model.branch(
                        parent["state"], dt, n_child_nodes
                    ),
                    dtype=float,
                )
            else:
                next_states = np.asarray(
                    reference_model.step(starting_states, dt, rng),
                    dtype=float,
                )
                if discretization.get("branching", "sample") == "martingale":
                    # Keep the exact Heston draws, but rescale the stock
                    # children so their average is s * exp(mu * dt).
                    # With mu = 0 every node is a martingale, hence
                    # arbitrage-free; variances are left unchanged.
                    target = parent["state"][0] * np.exp(
                        reference_model.mu * dt
                    )
                    next_states[:, 0] *= target / next_states[:, 0].mean()

            if next_states.shape != (n_child_nodes, 2):
                raise ValueError(
                    "reference_model.step must return shape "
                    "(reference_branches, 2)."
                )

            if not np.isfinite(next_states).all():
                raise ValueError(
                    "The reference model generated nonfinite states."
                )

            if not all(state_space(state) for state in next_states):
                raise ValueError(
                    "The reference model generated an inadmissible state."
                )

            # These probabilities describe transitions from this parent.
            parent["probabilities"] = np.full(
                n_child_nodes,
                1.0 / n_child_nodes,
            )

            for state in next_states:
                child_id = len(nodes)
                parent["children"].append(child_id)

                nodes.append({
                    "state": state.copy(),
                    "time_index": t + 1,
                    "children": [],
                    "probabilities": np.array([], dtype=float),
                })

                # These children will become parents on the next iteration.
                next_level.append(child_id)

        current_level = next_level

    return nodes
