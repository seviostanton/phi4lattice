import jax
import jax.numpy as jnp
from functools import partial


@partial(jax.jit, static_argnums=1)
def _magnetization_core(phi_x, spatial_axes, volume=None):
    '''
    Pure JIT’d kernel
    Returns array of magnetizations for each field configuration in phi_x
    '''

    m_array = phi_x.sum(axis=spatial_axes)
    if volume is not None:
        m_array = m_array / volume
    return m_array


def magnetization(phi_x, spatial_axes, volume=None):
    '''
    Returns array of magnetizations for each field configuration in phi_x
    '''
    return _magnetization_core(phi_x, spatial_axes, volume=volume)


def binder_cumulant(phi_x, spatial_axes, volume=None):
    """
    Returns Binder cumulant, but only for batched fields
    """
    m = magnetization(phi_x, spatial_axes, volume=volume)
    m4_ave = (m ** 4).mean()
    m2_ave = (m ** 2).mean()
    # schaefer's def:
    # return m4_ave / (m2_ave ** 2)

    # standard def:
    return 1.0 - m4_ave / (3 * m2_ave ** 2)


def binder_cumulant_from_means(means_dict: dict):
    """
    Computes the Binder cumulant from the precomputed means of m^2 and m^4.
    """
    m2_ave, m4_ave = means_dict["m2"], means_dict["m4"]
    return 1.0 - m4_ave / (3 * m2_ave ** 2)


def susceptibility(phi_x, spatial_axes, volume=None):
    m = magnetization(phi_x, spatial_axes, volume=volume)
    m_ave = m.mean()
    m2_ave = (m ** 2).mean()
    if volume is not None:
        susceptibility = volume * (m2_ave - m_ave ** 2)
    else:
        susceptibility = m2_ave - m_ave ** 2
    return susceptibility


def field_mean(phi_x, spatial_axes, volume=None):
    mean = phi_x.mean(axis=spatial_axes)
    if volume is not None:
        mean = mean / volume
    return mean


def field_variance(phi_x, spatial_axes, volume=None):
    mean = field_mean(phi_x, spatial_axes, volume=volume)
    mean2 = (phi_x ** 2).mean(axis=spatial_axes)
    variance = mean2 - mean ** 2
    return variance


def local_moment(phi_x, power, spatial_axes):
    return jnp.mean(phi_x**power, axis=spatial_axes)


def correlation(phi_x, separation, spatial_axes):
    """
    Returns the correlation function of phi_x at a given separation.
    separation: int or tuple of ints, specifying the shift along each spatial axis.
    example: separation=1 shifts the field by one lattice spacing along each spatial axis.
    separation=(1, 0, 0) shifts the field by one lattice spacing along the first spatial axis.
    """
    return jnp.mean(
        phi_x * jnp.roll(phi_x,
                         shift=separation,
                         axis=spatial_axes),
        axis=spatial_axes
    )

# def orbit_correlation(phi_x, offsets, spatial_axes):
#     """Returns the symmetry-averaged two-point correlation function."""
#     correlations = jax.vmap(
#         lambda separation: correlation(phi_x, separation, spatial_axes)
#     )(offsets)

#     return correlations.mean(axis=0)


def orbit_correlation(separation, d4_map, offsets, spatial_axes, scale=1):
    """Constructs a symmetry-averaged two-point correlator."""

    center = jnp.asarray(d4_map.shape) // 2
    orbit_id = d4_map[tuple(center + jnp.asarray(separation))]
    orbit_offsets = offsets[d4_map == orbit_id]

    def measure(phi_x):
        correlations = jax.vmap(
            lambda r: correlation(phi_x, r, spatial_axes)
        )(orbit_offsets)

        return scale * correlations.mean(axis=0)

    return measure
