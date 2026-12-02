import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import distrax
import functools
from flax import serialization
from pathlib import Path

# https://flax-linen.readthedocs.io/en/latest/guides/parallel_training/ensembling.html
# https://optax.readthedocs.io/en/stable/getting_started.html?utm_source
# https://github.com/google-deepmind/distrax?utm_source


class CNN_Conditioner(nn.Module):
    # will make params class for this eventually
    # number of spatial dimensions of fields
    D: int
    # number of output features
    #   affine transformation requires 2 output features, scale (exp(s)) and translation (t)
    #   u_i' = exp(s_i) * u_i + t_i
    out_features: int = 2
    n_hidden_layers: int = 2

    default_features: int = 32  # number of features in the CNN layers
    default_kernel_length: int = 3  # default kernel length for the convolutional layers

    hidden_features: tuple[int, ...] | None = None
    kernel_lengths: tuple[int, ...] | None = None

    conv_cls: type[nn.Module] = nn.Conv
    # padding type for the convolutional layers
    padding: str = "CIRCULAR"  # CIRCULAR is used for periodic boundary conditions

    @nn.compact
    def __call__(self, A):
        # determine the hidden features and kernel lengths based on the defaults if not provided
        hidden_features = (
            (self.default_features,) * self.n_hidden_layers
            if self.hidden_features is None
            else self.hidden_features
        )

        # construct the kernel lengths tuple based on the defaults if not provided
        kernel_lengths = (
            (self.default_kernel_length,) * (self.n_hidden_layers + 1)
            if self.kernel_lengths is None
            else self.kernel_lengths
        )

        # validate the number of hidden layers and kernel lengths
        if len(hidden_features) != self.n_hidden_layers:
            raise ValueError("Incorrect number of hidden layers.")

        if len(kernel_lengths) != self.n_hidden_layers + 1:
            # one more because there is an additional output convolutional layer
            raise ValueError("specify one kernel length per convolutional layer")

        # apply the hidden convolutional layers
        # Z_layer = W_layer A_{layer-1} + b_layer
        for features, k in zip(hidden_features, kernel_lengths[:-1]):
            Z = self.conv_cls(
                features=features,
                kernel_size=(k,) * self.D,
                padding=self.padding
            )(A)

            # tanh is an odd function, so it preserves the sign flip symmetry
            # of the conditoner/transformation we seek
            #    F(z, phi) = d <-> F(-z, -phi) = -d
            #    i.e., if we have a fine field and flip its sign,
            #    all of the detailed subfields flip sign as well
            # and because the action has Z_2 symmetry, 
            # the probability distribution is symmetric under sign flip
            # meaning a field phi is equally likely as -phi
            # and tanh has both of these properties
            A = nn.tanh(Z)

        Z = self.conv_cls(
            features=self.out_features,
            kernel_size=(kernel_lengths[-1],) * self.D,
            padding=self.padding
        )(A)

        return Z


class Coupling(nn.Module):
    # makes affine coupling layers for the normalizing flow

    conditioner: CNN_Conditioner
    parity: int = 0  # 0 for even, 1 for odd, either is physically valid

    bijector_type: str = "affine"
    spline_bound: float = 4.0

    @nn.compact
    def __call__(self,
                 d_sector,  # initially sector 0; d_00/phi_b for 2D field
                 condition,  # preceding known sectors d1 | d0, d2 | d1, d0 etc
                 inverse=False):

        D = self.conditioner.D
        spatial_axes = tuple(range(-D, 0))

        # create a checkerboard (parity) mask for the spatial dimensions
        mask = checkerboard_mask(
            spatial_shape=d_sector.shape[-D:],
            parity=self.parity
        )

        # assign the masked values to 0 to prevent the conditioner from seeing them
        # this ensures that the conditioner only sees the unmasked values
        # and does not use the masked values to make predictions
        d_masked = jnp.where(mask, d_sector, 0)

        # stack the background field and masked input to form the conditioner input
        # sort of like a two-channel input to the conditioner (red and green)
        A = jnp.concatenate((condition, d_masked[:, None, ...]), axis=1)
        # split_lattice() gives (batch_size, b^d, *coarse_shape)
        # cnn expects (batch_size, *spatial_shape, channels)
        A = jnp.moveaxis(A, 1, -1)

        # pass the stacked input through the conditioner to get the transformation parameters
        Z = self.conditioner(A)
        Z_neg = self.conditioner(-A)  # will need for sign flip enforcement

        if self.bijector_type == "affine":
            # conditioner gives 2 output channels: scale (exp(s)) and translation (t)
            # s = Z[..., 0]
            # t = Z[..., 1]

            # s is even, t is odd
            # g(z) = g_even(z) + g_odd(z)
            # g_even(z) = (g(z) + g(-z)) / 2
            # g_odd(z) = (g(z) - g(-z)) / 2
            s = (Z[..., 0] + Z_neg[..., 0]) / 2
            t = (Z[..., 1] - Z_neg[..., 1]) / 2

            # create a scalar affine transformation
            # https://github.com/google-deepmind/distrax/blob/main/distrax/_src/bijectors/scalar_affine.py?utm_source
            transform = distrax.ScalarAffine(
                scale=jnp.exp(s),
                shift=t
            )

        elif self.bijector_type == "rqs":
            Z = (Z + self.reflect_rqs_params(Z_neg)) / 2

            transform = distrax.RationalQuadraticSpline(
                params=Z,
                range_max=self.spline_bound,
                range_min=-self.spline_bound,
                boundary_slopes="identity"
            )

        else:
            raise ValueError("Unsupported bijector type.")

        # apply the inverse transformation if requested
        # used for upscale
        if inverse:
            # Inverse Jacobian determinant: used for likelihood training
            # `log|det J(y)| = -log|scale| = -s for the scalar affine transformation
            d_transformed, log_det_x = (
                transform.inverse_and_log_det(d_sector)
            )
        else:
            # Forward transformation: used for upscaling
            d_transformed, log_det_x = (
                transform.forward_and_log_det(d_sector)
            )

        d_out = jnp.where(mask, d_sector, d_transformed)

        # log_det_x holds the individual lattice contributions
        log_det_x = jnp.where(mask, 0, log_det_x)
        # sum over the spatial dimensions to get the total log determinant
        log_det = jnp.sum(log_det_x, axis=spatial_axes)

        return d_out, log_det

    @staticmethod
    def reflect_rqs_params(Z):

        n_bins = (Z.shape[-1] - 1) // 3

        widths = Z[..., :n_bins]
        heights = Z[..., n_bins:2 * n_bins]
        slopes = Z[..., 2 * n_bins:]

        return jnp.concatenate(
            (
                widths[..., ::-1],
                heights[..., ::-1],
                slopes[..., ::-1]
            ),
            axis=-1
        )


def checkerboard_mask(spatial_shape, parity=0):
    """
    Create a checkerboard mask for a given spatial shape and parity.
    On a periodic hypercubic lattice, every nearest neighbor has the opposite parity.
    So it's convenient to use a checkerboard mask for affine couplings.
    Args:
        spatial_shape (tuple): The shape of the spatial dimensions.
        parity (int): The desired parity (0 for even, 1 for odd).

    Returns:
        jnp.ndarray: A boolean array representing the checkerboard mask.
    """
    coords = jnp.indices(spatial_shape)
    # create a checkerboard mask based on the sum of coordinates modulo 2
    # mod 2 determines whether the sum of the coordinates is even or odd
    p = jnp.sum(coords, axis=0) % 2
    return p == parity  # check if the sum of coordinates matches the desired parity


class SectorFlow(nn.Module):
    """
    A normalizing flow for a single sector of the lattice.
    It iterates over the coupling layers to transform the sector data.
    Args:
        d_sector (jnp.ndarray): The data for the sector.
        condition (jnp.ndarray): The conditioning data.
        inverse (bool): Whether to apply the inverse transformation.

    Returns:
        tuple: The transformed sector data and the total log determinant.
    """
    conditioner: CNN_Conditioner
    coupling_cls: type[nn.Module] = Coupling

    n_coupling_blocks: int = 4
    coupling_types: tuple[str, ...] = ("affine",)
    spline_bound: float = 4.0
    n_bins: int = 8

    def setup(self):
        # create the coupling layers for the normalizing flow
        coupling_layers = []
        # block_length = len(self.coupling_types)

        for block_idx in range(self.n_coupling_blocks):
            for layer_idx, bijector_type in enumerate(self.coupling_types):
                # block_idx = l // block_length
                # layer_idx = l % block_length

                # bijector_type = self.coupling_types[layer_idx]

                if bijector_type == "affine":
                    out_features = 2

                elif bijector_type == "rqs":
                    out_features = 3 * self.n_bins + 1

                else:
                    raise ValueError("Unsupported bijector type.")

                # alternate between even and odd parities for the coupling layers
                parity = (block_idx + layer_idx) % 2

                layer = self.coupling_cls(
                    conditioner=self.conditioner.copy(
                        parent=None,
                        out_features=out_features
                    ),
                    parity=parity,
                    bijector_type=bijector_type,
                    spline_bound=self.spline_bound
                )

                coupling_layers.append(layer)

        self.coupling_layers = tuple(coupling_layers)

        # self.coupling_layers = tuple(
        #     self.affine_coupling_cls(
        #         conditioner=self.conditioner.copy(parent=None),
        #         parity=l % 2
        #     )
        #     # alternate between even and odd parities for the coupling layers
        #     for l in range(self.n_coupling_layers)
        # )

    def __call__(self, d_sector, condition, inverse=False):
        # initialize the total log determinant to zero
        log_det_total = 0.0

        # determine the order of transformations based on whether the flow is inverse
        #    suppose setup() construcs 4 layers self.coupling_layers = (f1, f2, f3, f4)
        #    then forward z->f1->f2->f3->f4->d' (upscaling)
        #    and inverse d->f4^-1->f3^-1->f2^-1->f1^-1->z (training)
        layers = (
            self.coupling_layers[::-1]
            if inverse
            else self.coupling_layers
        )

        for layer in layers:
            d_sector, log_det_layer = layer(
                d_sector,
                condition,
                inverse=inverse
            )

            log_det_total += log_det_layer

        return d_sector, log_det_total


class ConditionalFlow(nn.Module):
    """
    iterates over sectors, applying the sector flow to each one in sequence.
    outputs all transformed sectors and the total log determinant.
    Args:
        sublattices (jnp.ndarray): The sublattice data.

    Returns:
        tuple: The transformed data and the total log determinant.
    """
    sector_flow: SectorFlow
    b: int = 2

    def setup(self):
        D = self.sector_flow.conditioner.D

        self.sector_flows = tuple(
            self.sector_flow.copy(parent=None)
            for i in range(1, self.b**D)
        )

    def __call__(self, sublattices):
        return self.inverse(sublattices)

    def inverse(self, sublattices):
        """
        inverse pass through the conditional flow model.
        Transforms the detailed fields (d) into latent fields (z).
        """
        # phi_b = sublattices[:, 0]
        # d_fields = sublattices[:, 1:]

        log_det_total = 0.0
        z_sectors = []

        for i, flow in enumerate(self.sector_flows, start=1):

            d_sector = sublattices[:, i]  # current sector
            condition = sublattices[:, :i]  # prior knowledge (known sectors)
            # note: the first sector (i=0) is the base sector (phi_b) and does not need a flow

            # inverse solves for z, latent field
            z_sector, log_det_sector = flow(
                d_sector,
                condition,
                inverse=True
            )

            z_sectors.append(z_sector)
            log_det_total += log_det_sector

        z_fields = jnp.stack(z_sectors, axis=1)

        return z_fields, log_det_total

    def forward(self, phi_c, z_fields):
        """
        Forward pass through the conditional flow model.
        Creates missing detailed fields needed to upscale the coarse field configurations.

        Args:
            phi_c (jnp.ndarray): Coarse field configurations.
            z_fields (jnp.ndarray): Latent variables for each sector.

        Returns:
            sublattices (jnp.ndarray): Generated detail field configurations.
            log_det_total (jnp.ndarray): Total log determinant of the Jacobian.
        """

        # initially, only the coarse field is known
        # add a new axis for the sector dimension (N,)+(L,)*d ->(N, 1,)+(L,)*d
        sublattices = phi_c[:, None, ...]

        log_det_total = 0.0

        for i, flow in enumerate(self.sector_flows):

            z_sector = z_fields[:, i]

            # forward solves for d, detail field
            d_sector, log_det_sector = flow(
                z_sector,
                condition=sublattices,
                inverse=False
            )

            # append the generated detail sector
            sublattices = jnp.concatenate(
                (sublattices, d_sector[:, None, ...]),
                axis=1
            )

            log_det_total += log_det_sector

        return sublattices, log_det_total


@functools.partial(
    jax.jit,
    static_argnames=("CF_model",)
)
def nll_loss(params, CF_model, sublattices):
    # negative log likelihood loss

    # Z_layer = W_layer A_{layer-1} + b_layer
    z_fields, log_det = CF_model.apply(
        {"params": params},  # weights and biases
        sublattices
    )

    # define the base distribution as a standard normal distribution
    base_distribution = distrax.Normal(
        loc=jnp.zeros(z_fields.shape[1:]),
        scale=1.0
    )

    # independent distribution over all dimensions except the batch dimension
    # 0 subscript refers to the initial probability distribution
    # https://github.com/google-deepmind/distrax/blob/main/distrax/_src/distributions/independent.py
    # we initialize a distribution that the network learns to transform into the target distribution
    p0 = distrax.Independent(
        base_distribution,
        reinterpreted_batch_ndims=z_fields.ndim - 1
    )

    # negative log likelihood loss
    loss = -jnp.mean(p0.log_prob(z_fields) + log_det)
    return loss


@functools.partial(jax.jit,
                   static_argnames=("model", "optimizer")
                   )
def train_step(params,
               opt_state,
               sublattices,
               model: ConditionalFlow,
               optimizer: optax.GradientTransformation):

    loss, grads = jax.value_and_grad(nll_loss)(
        params,
        model,
        sublattices
    )

    updates, opt_state = optimizer.update(
        grads,
        opt_state,
        params
    )

    params = optax.apply_updates(params, updates)

    return params, opt_state, loss

# @functools.partial(jax.jit, static_argnames=("model",))
# def eval_step(params, sublattices, model: ConditionalFlow):
#     # want to evaluate validation in batches
#     # to avoid entire data set in memory
#     return nll_loss(params, model, sublattices)


def evaluate(params,
             sublattices,
             model: ConditionalFlow,
             sub_batch_size: int):

    n_configs = sublattices.shape[0]
    total_loss = 0.0

    for start in range(0, n_configs, sub_batch_size):

        batch = sublattices[start:start + sub_batch_size]

        loss = nll_loss(params, model, batch)

        total_loss += loss * batch.shape[0]

    return total_loss / n_configs


def train(
    params,
    opt_state,
    # sublattices,
    train_sublattices,
    val_sublattices,
    model: ConditionalFlow,
    optimizer: optax.GradientTransformation,
    key,
    n_epochs: int,
    sub_batch_size: int  # number of configurations per training step
):

    n_configs = train_sublattices.shape[0]
    train_loss_history = []
    val_loss_history = []

    best_val_loss = float("inf")
    best_params = None
    best_opt_state = None
    best_epoch = None

    for epoch in range(n_epochs):

        # randomly shuffle the training configurations
        key, subkey = jax.random.split(key)
        indices = jax.random.permutation(subkey, n_configs)

        epoch_loss = 0.0

        for start in range(0, n_configs, sub_batch_size):

            batch_indices = indices[start:start + sub_batch_size]
            batch = train_sublattices[batch_indices]

            params, opt_state, loss = train_step(
                params,
                opt_state,
                batch,
                model,
                optimizer
            )

            epoch_loss += loss * batch.shape[0]

        epoch_loss /= n_configs
        train_loss_history.append(epoch_loss)

        # evaluate the validation loss
        val_loss = evaluate(
            params,
            val_sublattices,
            model,
            sub_batch_size
        )

        val_loss_history.append(val_loss)

        if jnp.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = params
            best_opt_state = opt_state
            best_epoch = epoch

    loss_history = {
        "train": jnp.stack(train_loss_history),
        "validation": jnp.stack(val_loss_history)
    }

    if best_params is None:
        raise ValueError("No finite validation loss encountered.")

    best_state = {
        "params": best_params,
        "opt_state": best_opt_state,
        "epoch": best_epoch,
        "val_loss": best_val_loss
    }
    results = {
        "params": params,
        "opt_state": opt_state,
        "best_state": best_state,
        "loss_history": loss_history
    }
    return results


def generate_sublattices(params,
                         phi_c,
                         model: ConditionalFlow,
                         key):

    D = model.sector_flow.conditioner.D
    n_detail_sectors = model.b**D - 1

    z_shape = (
        phi_c.shape[0],
        n_detail_sectors,
        *phi_c.shape[1:]
    )

    # sample from the base distribution p0(z)
    z_fields = jax.random.normal(
        key,
        shape=z_shape,
        dtype=phi_c.dtype
    )

    sublattices, log_det = model.apply(
        {"params": params},
        phi_c,
        z_fields,
        method=model.forward
    )

    return sublattices, log_det


def split_dataset(sublattices,
                  key,
                  validation_fraction: float = 0.1,
                  test_fraction: float = 0.1):

    n_configs = sublattices.shape[0]

    n_val = int(validation_fraction * n_configs)
    n_test = int(test_fraction * n_configs)
    n_train = n_configs - n_val - n_test

    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("Invalid dataset partition sizes.")

    indices = jax.random.permutation(key, n_configs)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    datasets = {
        "train": sublattices[train_indices],
        "validation": sublattices[val_indices],
        "test": sublattices[test_indices],
    }
    return datasets


def save_checkpoint(path,
                    state: dict  # results["best_state"]
                    ):
    # Ensure the parent directory exists before saving the checkpoint.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Serialize the state and write it to the specified path.
    path.write_bytes(serialization.to_bytes(state))


def load_checkpoint(path,
                    template: dict
                    ):
    """
    Load a serialized training state from disk.

    Args:
        path: Path to the saved checkpoint.
        template: State dictionary with the same PyTree structure
            as the saved state. Can be constructed using
            initialize_state().

    Returns:
        dict: Restored training state.

    Example:
        template = initialize_state(
            model,
            optimizer,
            example_sublattices,
            key
        )

        state = load_checkpoint(path, template)
    """
    path = Path(path)

    return serialization.from_bytes(
        template,
        path.read_bytes()
    )


def initialize_state(model: ConditionalFlow,
                     optimizer: optax.GradientTransformation,
                     sublattices,
                     key):

    params = model.init(key, sublattices)["params"]
    opt_state = optimizer.init(params)

    state = {
        "params": params,
        "opt_state": opt_state,
        "epoch": -1,
        "val_loss": float("inf")
    }

    return state
