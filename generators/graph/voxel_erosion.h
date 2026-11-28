#ifndef VOXEL_EROSION_H
#define VOXEL_EROSION_H

// Starfall: eroded terrain for the Erosion graph node. A base noise (any FastNoiseLite setup) raised to `amplitude`
// metres, then octaves of gullies: per jittered 3D cell, a periodic stripe across the local downhill direction, so
// the stripe lines run downhill; blended over the 27 cells around the point. Each octave's own slope is added to the
// slope the next octave follows, so the lines bend and branch like a drainage network. Gullies fade in with slope
// (nothing on flats) and scale with `strength` (0: the base noise alone).
//
// Only + - * /, sqrt and floor, and integer hashing: no transcendental functions, so the game's C# copy
// (World/Stack/Erosion.cs) gives the same floats bit for bit (the engine is built with -ffp-contract=off).

#include "../../util/noise/fast_noise_lite/fast_noise_lite.h"
#include <cstdint>

namespace zylann::voxel {

// Trivial (graph node params are copied as raw bytes); the node's defaults are in nodes/noise.h.
struct ErosionSettings {
	float amplitude; // m: the base noise's height
	float step; // m: finite-difference step for the base noise's slope
	float depth; // m: the first gully octave's height
	float size; // m: the first gully octave's cell size
	int octaves; // gully octaves
	float gain; // each octave's depth over the one before
	float lacunarity; // each octave's frequency over the one before
	float slope_lo; // slope (m/m) where gullies start
	float slope_hi; // slope where they are at full depth
	float strength; // 0..: gully depth multiplier (0 = none)
	int seed;
	float branch; // how much each octave's own slope steers the next (0: all follow the base's downhill)
	float stripes; // gully periods per cell
};

float erosion_height(const ZN_FastNoiseLite &noise, const ErosionSettings &s, float x, float y, float z);

} // namespace zylann::voxel

#endif // VOXEL_EROSION_H
