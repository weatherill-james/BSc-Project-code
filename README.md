# Digit reader (web app)

This branch only hosts a phone web app for the 10k-point wLS-SVM model from this
repository. It shares no history with `main`, and `main` was not changed.

- `index.html` – the app (draw a digit; the model classifies it on the device)
- `model/` – `wlssvm_model_10k.npz` repacked for the browser: training images and
  float32 alphas stored losslessly as greyscale PNGs, plus test-set statistics
- `icons/`, `splash/`, `manifest.webmanifest`, `sw.js` – home-screen icon, launch screens and offline support

The tab bar glass is plain CSS. The three buttons on the drawing box use
[simple-liquid-glass](https://github.com/lucaperullo/simple-liquid-glass) 6.0.0 (MIT),
loaded from jsDelivr with a pinned integrity hash, to refract the drawing live.

To remove the app, delete the `gh-pages` branch.
