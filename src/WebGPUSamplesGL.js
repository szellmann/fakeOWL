// For OpenGL programs run in browsers (the samples' viewer): WebGL 1, which
// Emscripten's legacy GL emulation runs on, samples textures whose sizes
// are not powers of two as black unless they clamp to their edges (without
// mipmaps), where desktop OpenGL repeats them. Such textures are made to
// clamp, which is what repeating would have looked like for frame buffer
// textures.
if (typeof WebGLRenderingContext !== 'undefined') {
  const texImage2D = WebGLRenderingContext.prototype.texImage2D;
  const pow2 = (n) => n > 0 && (n & (n - 1)) == 0;
  WebGLRenderingContext.prototype.texImage2D = function(...args) {
    const result = texImage2D.apply(this, args);
    // (target, level, internalformat, width, height, border, format, type, pixels)
    if (args.length >= 9 && args[0] === this.TEXTURE_2D && args[1] === 0 && !(pow2(args[3]) && pow2(args[4]))) {
      this.texParameteri(this.TEXTURE_2D, this.TEXTURE_WRAP_S, this.CLAMP_TO_EDGE);
      this.texParameteri(this.TEXTURE_2D, this.TEXTURE_WRAP_T, this.CLAMP_TO_EDGE);
    }
    return result;
  };
}
