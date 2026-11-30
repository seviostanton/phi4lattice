from . import blocking
from . import normalizing_flow as nf
import jax
import jax.numpy as jnp
from .lattice import Phi4Lattice
from .params import HMCConfig, LatticeGeometry

def upscale(
    params,
    phi_c,
    K,
    model: nf.ConditionalFlow,
    key
):

    D = model.sector_flow.conditioner.D
    b = model.b
    spatial_axes = tuple(range(-D, 0))

    # generate missing detail sectors
    sublattices, log_det = nf.generate_sublattices(
        params,
        phi_c,
        model,
        key
    )

    # reconstruct the smoothed fine lattice
    psi_f_tilde = blocking.merge_lattice(
        sublattices,
        b=b,
        d=D
    )

    # obtain the inverse smoothing kernel
    K_inv = blocking.invert_kernel(
        K,
        spatial_shape=psi_f_tilde.shape[-D:]
    )

    # invert the smoothing operation
    phi_f_tilde = blocking.apply_smoothing_kernel(
        psi_f_tilde,
        K_inv,
        spatial_axes
    )

    return phi_f_tilde


def rethermalize(phi_f_tilde,
                 lat_fine: Phi4Lattice,
                 cfg: HMCConfig,
                 key,
                 measure_fns_dict=None
                 ) -> Phi4Lattice:

    if phi_f_tilde.shape != lat_fine.phi_x.shape:
        raise ValueError("Incompatible lattice shapes.")

    if not cfg.metropolis:
        raise ValueError("Rethermalization requires Metropolis correction.")

    lat_fine.phi_x = phi_f_tilde
    lat_fine.mom_x = jnp.zeros_like(phi_f_tilde)

    return lat_fine.run_HMC(
        cfg=cfg,
        seed=key,
        randomize_keys=False,
        measure_fns_dict=measure_fns_dict
        )


def cascade_upscale(
    params,
    lat_coarse: Phi4Lattice,
    K,
    model: nf.ConditionalFlow,
    cfg: HMCConfig,
    key,
    n_stages: int
):

    b = model.b

    lat = lat_coarse
    histories = {}

    for stage in range(n_stages):

        key, upscale_key, hmc_key = jax.random.split(key, 3)

        # generate the fine field
        phi_f_tilde = upscale(
            params,
            lat.phi_x,
            K,
            model,
            upscale_key
        )

        # construct the fine lattice geometry
        geom_fine = LatticeGeometry(
            spacing_arr=lat.geom.spacing_arr,
            length_arr=b * lat.geom.length_arr
        )

        # construct the fine lattice
        lat_fine = Phi4Lattice(
            model=lat.model,
            geom=geom_fine,
            hmc_config=cfg,
            n_keys=lat.phi_x.shape[0]
        )

        # rethermalize the generated field
        lat_fine = rethermalize(
            phi_f_tilde,
            lat_fine,
            cfg,
            hmc_key
        )

        # store the trajectory history for the current lattice shape
        histories[geom_fine.lat_shape] = (
            lat_fine.trajectory_history
        )

        # fine lattice becomes the next coarse lattice
        lat = lat_fine

    return lat, histories