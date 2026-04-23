#pragma once

// Write an RGB float buffer [0,1] to a PNG file.
// pixels: width*height*3 floats in row-major order (top to bottom).
bool write_png(const char* filename, const float* pixels, int width, int height);

// Write an RGB float buffer [0,1] to a binary (P6) PPM file.
// Much faster than PNG (no compression) — used by the interactive viewer.
bool write_ppm(const char* filename, const float* pixels, int width, int height);

// Dispatch by filename extension (.ppm → PPM, else PNG).
bool write_image(const char* filename, const float* pixels, int width, int height);
