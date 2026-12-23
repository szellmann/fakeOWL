// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// For programs built with the WebGPU backend (linked with --post-js): the
// files a program wrote into its working directory (in Emscripten's
// in-memory file system), such as the images the samples render, become
// downloads on the page when it exits. With ?logFiles in the page's URL,
// they are also logged (FILE:<name>:<base64>), for test drivers.

Module['onExit'] = (function(previous) {
  return function(code) {
    if (previous) previous(code);
    if (typeof document === 'undefined' || typeof FS === 'undefined') return;
    const logFiles = typeof location !== 'undefined' && new URLSearchParams(location.search).has('logFiles');
    let names = [];
    try { names = FS.readdir(FS.cwd()); } catch (e) { return; }
    for (const name of names) {
      if (!/\.(png|ppm|pfm|jpg|exr|bmp|tga)$/i.test(name)) continue;
      const data = FS.readFile(name);
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([data]));
      a.download = name;
      a.textContent = 'Download ' + name;
      a.style.display = 'block';
      document.body.appendChild(a);
      if (logFiles) {
        let bin = '';
        for (let i = 0; i < data.length; i += 32768)
          bin += String.fromCharCode.apply(null, data.subarray(i, i + 32768));
        console.log('FILE:' + name + ':' + btoa(bin));
      }
    }
  };
})(Module['onExit']);
