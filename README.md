# Digit reader (web app)

This branch only hosts a phone web app for the 10k-point wLS-SVM model from this
repository. It shares no history with `main`, and `main` was not changed.

- `index.html` – the app (draw a digit; the model classifies it on the device)
- `model/` – `wlssvm_model_10k.npz` repacked for the browser: training images and
  float32 alphas stored losslessly as greyscale PNGs, plus test-set statistics
- `icons/`, `manifest.webmanifest`, `sw.js` – home-screen icon and offline support

The glass effect uses [simple-liquid-glass](https://github.com/lucaperullo/simple-liquid-glass)
6.0.0 (MIT), loaded from jsDelivr with a pinned integrity hash. If it cannot load,
a plain CSS glass is used instead.

To remove the app, delete the `gh-pages` branch.
