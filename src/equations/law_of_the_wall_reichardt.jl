# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    LawOfTheWallReichardt(; kappa = 0.38, C = 4.1)

Law of the wall by Reichardt (1951) for the [`WallModel`](@ref). It describes the mean
velocity profile of a turbulent boundary layer from the viscous sublayer through the buffer
layer up to the logarithmic layer by the single smooth formula
```math
u^+ = \frac{1}{\kappa} \ln(1 + \kappa y^+)
      + \left(C - \frac{\ln \kappa}{\kappa}\right)
        \left(1 - e^{-y^+ / 11} - \frac{y^+}{11} e^{-y^+ / 3}\right).
```
Here, ``u^+ = u_\parallel / u_\tau`` is the velocity parallel to the wall and
``y^+ = y u_\tau / \nu`` the wall distance in wall units, where ``u_\tau`` is the friction
velocity and ``\nu`` is the kinematic viscosity. For large ``y^+``, the formula approaches
the logarithmic law ``u^+ = \ln(y^+) / \kappa + C`` with the von Kármán constant ``\kappa``.
The default values of ``\kappa`` and ``C`` are the ones used by
- A. Frère, C. Carton de Wiart, K. Hillewaert, P. Chatelain, G. Winckelmans (2017)
  Application of wall-models to discontinuous Galerkin LES
  [DOI: 10.1063/1.4998977](https://doi.org/10.1063/1.4998977)

Reference for the law of the wall:
- H. Reichardt (1951)
  Vollständige Darstellung der turbulenten Geschwindigkeitsverteilung in glatten Leitungen
  [DOI: 10.1002/zamm.19510310704](https://doi.org/10.1002/zamm.19510310704)
"""
struct LawOfTheWallReichardt{RealT <: Real} <: AbstractLawOfTheWall
    kappa::RealT # von Kármán constant
    C::RealT # additive constant of the logarithmic law
end

function LawOfTheWallReichardt(; kappa = 0.38, C = 4.1)
    RealT = float(promote_type(typeof(kappa), typeof(C)))
    return LawOfTheWallReichardt{RealT}(kappa, C)
end

# Velocity parallel to the wall `u⁺(y⁺)` in wall units and its derivative `du⁺/dy⁺`,
# see `friction_velocity`
@inline function velocity_plus(y_plus, law::LawOfTheWallReichardt)
    (; kappa, C) = law
    B = C - log(kappa) / kappa
    return (log1p(kappa * y_plus) / kappa +
            B * (1 - exp(-y_plus / 11) - y_plus / 11 * exp(-y_plus / 3)))
end

@inline function velocity_plus_derivative(y_plus, law::LawOfTheWallReichardt)
    (; kappa, C) = law
    B = C - log(kappa) / kappa
    exp_3 = exp(-y_plus / 3)
    return (1 / (1 + kappa * y_plus) +
            B * (exp(-y_plus / 11) - exp_3 + y_plus / 3 * exp_3) / 11)
end
end # @muladd
