# Explainable AI for Wireless Decision-Making (Frontend Only)

This is a **static, frontend-only** browser simulation that:

- Simulates **analog-like** waveforms (sine/square/triangle/polynomial/custom expression) through an explicit channel (AWGN + optional impulsive noise + interference + simple fading)
- Simulates **digital modulation** schemes (**ASK / PSK / FSK**) end-to-end (bitstream → modulate → channel → demodulate → BER)
- Uses a **tiny interpretable linear controller** to choose **modulation** and **power** to minimize BER
- Provides explanations:
  - Feature contributions (positive/negative influence)
  - Counterfactuals (“minimal change to flip decision”)
  - Sensitivity / stability indicator

## Run

No installs. No backend. No packages.

1. Open `index.html` in a browser (Chrome/Edge recommended).
2. Move sliders and watch:
   - Time-domain waveform
   - Frequency-domain magnitude spectrum (small DFT)
   - BER comparison across enabled modulations
   - ML decision + explanations

## Notes

- This is a demo for **interpretability + causal reasoning**, not a high-fidelity RF simulator.
- The simulation is **deterministic**: the same settings produce the same results (seeded RNG).

