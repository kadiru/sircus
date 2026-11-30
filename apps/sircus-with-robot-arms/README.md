# Sircus with robot arms

This is the named entry point for the existing two-arm application. Its tested
implementation stays in `sircus/simulation`, `sircus/physical_trials`,
`sircus/perception` and `sircus/two-arm` while the integration owner coordinates
any later source relocation. This directory does not duplicate those controllers
or change their behavior.

- [Existing dashboard and simulation setup](../../docs/UBUNTU_SETUP.md)
- [Physical operator and mock adapter](../../sircus/physical_trials/README.md)
- [Current project state](../../docs/PROJECT_STATE.md)
- [Audio contribution, draft PR #1](https://github.com/kadiru/sircus/pull/1)
- [Dashboard/audio integration, draft PR #4](https://github.com/kadiru/sircus/pull/4)

The desktop hand-play application is `apps/sircus-standalone`. Its portable
bundle contains no code from this robot application. The reusable native audio
engine and original sounds live in `lib/sircus-audio`. The robot dashboard does
**not yet consume that new Swift library**; its existing audio integration remains
on the separate audio branches. A later integration can share the catalog, or
wrap the sampler behind its nonblocking event interface, without putting robot
commands in the handheld application.

`./apps/sircus-with-robot-arms/run-simulation.sh` launches the existing offline
viewer on localhost:8775 with physical control disabled. It accepts only an
optional port number. `SIRCUS_PYTHON` can point to your existing simulation
environment; otherwise it uses `sircus/simulation/.venv/bin/python`. Follow the
existing setup documentation for those dependencies. This wrapper does not
start a Viam server and cannot switch to hardware mode. It is not automatically
launched by the standalone app or its build.

For physical operation, use the existing operator documentation and its hardware
authorization boundary. No service deployment accompanies this source change.
