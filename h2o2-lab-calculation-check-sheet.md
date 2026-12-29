# H₂O₂ Decomposition Lab — Calculation Check Sheet

The uploaded lab sheet has blank temperature and initial-rate entries, so the parts that do not depend on your measured slopes are completed below. Send the six measured values listed at the end and the remaining entries can be finished without inventing data.

## 1. Pre-lab molarities

Molar mass of \(\mathrm{H_2O_2}\approx34.02\ \mathrm{g/mol}\).

For the \(3.0\%\) solution:

\[
3.0\%=\frac{3.0\ \mathrm{g}}{100.0\ \mathrm{mL}}
=\frac{30.\ \mathrm{g}}{1.000\ \mathrm{L}}
\]

\[
[\mathrm{H_2O_2}]
=\frac{30.\ \mathrm{g/L}}{34.02\ \mathrm{g/mol}}
=0.8819\ \mathrm{M}
=\boxed{0.88\ \mathrm{M}}
\]

The \(3.0\%\) label has two significant figures, so the reported molarity has two significant figures. Keep \(0.8819\ \mathrm{M}\) unrounded during later calculations.

For the \(1.5\%\) solution:

\[
[\mathrm{H_2O_2}]=\frac{0.8819}{2}=0.4409\ \mathrm{M}
=\boxed{0.44\ \mathrm{M}}
\]

| Part | \([\mathrm{H_2O_2}]\) before mixing | \([\mathrm{KI}]\) before mixing |
|---|---:|---:|
| I | \(0.88\ \mathrm{M}\) | \(1.00\ \mathrm{M}\) |
| II | \(0.88\ \mathrm{M}\) | \(0.50\ \mathrm{M}\) |
| III | \(0.44\ \mathrm{M}\) | \(1.00\ \mathrm{M}\) |
| IV | \(0.88\ \mathrm{M}\) | \(1.00\ \mathrm{M}\) |

## 2. Concentrations after mixing

Each trial mixes \(4.00\ \mathrm{mL}\) peroxide solution with \(1.00\ \mathrm{mL}\) KI solution, for a total volume of \(5.00\ \mathrm{mL}\).

\[
[\mathrm{H_2O_2}]_{\text{after}}
=[\mathrm{H_2O_2}]_{\text{before}}\left(\frac{4.00}{5.00}\right)
\]

\[
[\mathrm{I^-}]_{\text{after}}
=[\mathrm{KI}]_{\text{before}}\left(\frac{1.00}{5.00}\right)
\]

| Part | \([\mathrm{H_2O_2}]\) after mixing | \([\mathrm{I^-}]\) after mixing |
|---|---:|---:|
| I | \(\boxed{0.71\ \mathrm{M}}\) | \(\boxed{0.200\ \mathrm{M}}\) |
| II | \(\boxed{0.71\ \mathrm{M}}\) | \(\boxed{0.10\ \mathrm{M}}\) |
| III | \(\boxed{0.35\ \mathrm{M}}\) | \(\boxed{0.200\ \mathrm{M}}\) |
| IV | \(\boxed{0.71\ \mathrm{M}}\) | \(\boxed{0.200\ \mathrm{M}}\) |

Unrounded values to carry into \(k\) calculations:

- Parts I, II, IV: \([\mathrm{H_2O_2}]=0.7055\ \mathrm{M}\)
- Part III: \([\mathrm{H_2O_2}]=0.3527\ \mathrm{M}\)
- Parts I, III, IV: \([\mathrm{I^-}]=0.2000\ \mathrm{M}\)
- Part II: \([\mathrm{I^-}]=0.1000\ \mathrm{M}\) before final rounding

## 3. Convert pressure slope to molar rate

If the measured initial slope is \(s\) in \(\mathrm{atm/s}\), then

\[
\text{Rate}=\frac{s}{RT}
\]

with

\[
R=0.082057\ \mathrm{L\,atm\,mol^{-1}K^{-1}}
\]

and \(T\) in kelvin. The result is in \(\mathrm{mol\,L^{-1}s^{-1}}\).

Use the room-temperature bath temperature for Parts I–III and the warm-bath temperature for Part IV.

## 4. Determine the orders

Assume

\[
\text{Rate}=k[\mathrm{H_2O_2}]^m[\mathrm{I^-}]^n
\]

### Order in iodide, \(n\): compare Parts I and II

Only \([\mathrm{I^-}]\) changes, by a factor of 2:

\[
n=\frac{\ln(\text{Rate}_{I}/\text{Rate}_{II})}{\ln 2}
\]

Round \(n\) to the nearest whole number.

### Order in hydrogen peroxide, \(m\): compare Parts I and III

Only \([\mathrm{H_2O_2}]\) changes, by a factor of 2:

\[
m=\frac{\ln(\text{Rate}_{I}/\text{Rate}_{III})}{\ln 2}
\]

Round \(m\) to the nearest whole number.

The expected result for this lab is normally

\[
\boxed{\text{Rate}=k[\mathrm{H_2O_2}][\mathrm{I^-}]}
\]

but report the orders your measured rates actually give.

## 5. Rate constant

If your data give \(m=n=1\), calculate \(k\) separately for Parts I–III:

\[
k=\frac{\text{Rate}}{[\mathrm{H_2O_2}][\mathrm{I^-}]}
\]

Then average \(k_I\), \(k_{II}\), and \(k_{III}\). Do **not** include Part IV in that average because Part IV is at a different temperature.

For first order in each reactant, overall order is 2, so

\[
\boxed{\text{units of }k=\mathrm{M^{-1}s^{-1}}}
\]

Calculate \(k_{IV}\) separately for the activation-energy calculation.

## 6. Activation energy from Parts I and IV

Parts I and IV have the same concentrations but different temperatures:

\[
\ln\left(\frac{k_{IV}}{k_I}\right)
=-\frac{E_a}{R}\left(\frac1{T_{IV}}-\frac1{T_I}\right)
\]

Equivalently,

\[
\boxed{
E_a=
\frac{R\ln(k_{IV}/k_I)}
{\left(1/T_I\right)-\left(1/T_{IV}\right)}
}
\]

Use \(R=8.314\ \mathrm{J\,mol^{-1}K^{-1}}\) and temperatures in kelvin. This gives \(E_a\) in \(\mathrm{J/mol}\); divide by \(1000\) for \(\mathrm{kJ/mol}\).

## Values needed to finish the numerical table

Send these six measured values exactly as recorded, including their decimal places:

1. Room-temperature bath temperature for Parts I–III, in \(^\circ\mathrm{C}\)
2. Warm-bath temperature for Part IV, in \(^\circ\mathrm{C}\)
3. Initial rate for Part I, in \(\mathrm{atm/s}\)
4. Initial rate for Part II, in \(\mathrm{atm/s}\)
5. Initial rate for Part III, in \(\mathrm{atm/s}\)
6. Initial rate for Part IV, in \(\mathrm{atm/s}\)

Also send your calculated \(m\), \(n\), average \(k\), and \(E_a\) if you want those checked directly.
