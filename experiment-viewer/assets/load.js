"use strict";

// Separate local scripts work from a folder opened directly in the browser.
(async function loadViewer() {
  const status = document.getElementById("loading");
  function fail(message) {
    document.getElementById("ready").hidden = true;
    status.hidden = false;
    status.textContent = message;
  }

  if (!globalThis.POINTNET_GZIP) {
    fail("The validation data is missing. Extract the full experiment-viewer folder, including data/validation.js, and reopen index.html.");
    return;
  }
  if (typeof DecompressionStream !== "function" || !Blob.prototype.stream) {
    fail("This browser cannot unpack the validation data. Open index.html in a current version of Chrome, Edge, Firefox or Safari.");
    return;
  }
  try {
    status.textContent = "Unpacking the validation results…";
    const binary = atob(globalThis.POINTNET_GZIP);
    globalThis.POINTNET_GZIP = null;
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    globalThis.POINTNET = await new Response(stream).json();
    if (!globalThis.POINTNET?.scale?.through || !globalThis.POINTNET?.truth?.length) {
      throw new Error("Missing experiment records");
    }
  } catch {
    fail("The validation data could not be read. Extract data/validation.js and the viewer from the same download, then reopen index.html.");
    return;
  }

  status.textContent = "Preparing the comparisons…";
  const script = document.createElement("script");
  script.src = "assets/app.js";
  script.onerror = () => fail("The viewer script is missing. Check assets/app.js and reopen index.html.");
  script.onload = () => {
    if (document.getElementById("ready").hidden) {
      fail("The viewer could not start. Extract all files from the same download and reopen index.html.");
    }
  };
  document.head.appendChild(script);
})();
