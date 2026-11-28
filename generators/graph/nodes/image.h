#include "../../../constants/voxel_constants.h"
#include "../../../util/godot/classes/image.h"
#include "../../../util/profiling.h"
#include "../image_range_grid.h"
#include "../node_type_db.h"
#include "../voxel_sparse_mask.h"
#include "../voxel_site_field.h"
#include "../voxel_carve_field.h"

namespace zylann::voxel::pg {

inline float get_pixel_repeat(const Image &im, int x, int y, int w, int h) {
	return im.get_pixel(math::wrap(x, w), math::wrap(y, h)).r;
}

inline float get_pixel_repeat_linear(const Image &im, float x, float y, int im_w, int im_h) {
	const int x0 = int(Math::floor(x));
	const int y0 = int(Math::floor(y));

	const float xf = x - x0;
	const float yf = y - y0;

	const float h00 = get_pixel_repeat(im, x0, y0, im_w, im_h);
	const float h10 = get_pixel_repeat(im, x0 + 1, y0, im_w, im_h);
	const float h01 = get_pixel_repeat(im, x0, y0 + 1, im_w, im_h);
	const float h11 = get_pixel_repeat(im, x0 + 1, y0 + 1, im_w, im_h);

	// Bilinear filter
	const float h = Math::lerp(Math::lerp(h00, h10, xf), Math::lerp(h01, h11, xf), yf);

	return h;
}

inline float skew3(float x) {
	return (x * x * x + x) * 0.5f;
}

inline math::Interval skew3(math::Interval x) {
	return (cubed(x) + x) * 0.5f;
}

// This is mostly useful for generating planets from an existing heightmap
inline float sdf_sphere_heightmap(
		float x,
		float y,
		float z,
		float r,
		float m,
		const Image &im,
		float min_h,
		float max_h,
		float norm_x,
		float norm_y
) {
	const float d = Math::sqrt(x * x + y * y + z * z) + 0.0001f;
	const float sd = d - r;
	// Optimize when far enough from heightmap.
	// This introduces a discontinuity but it should be ok for clamped storage
	const float margin = 1.2f * (max_h - min_h);
	if (sd > max_h + margin || sd < min_h - margin) {
		return sd;
	}
	const float nx = x / d;
	const float ny = y / d;
	const float nz = z / d;
	// TODO Could use fast atan2, it doesn't have to be precise
	// https://github.com/ducha-aiki/fast_atan2/blob/master/fast_atan.cpp
	const float uvx = -Math::atan2(nz, nx) * zylann::math::INV_TAU<float> + 0.5f;
	// This is an approximation of asin(ny)/(PI/2)
	// TODO It may be desirable to use the real function though,
	// in cases where we want to combine the same map in shaders
	const float ys = skew3(ny);
	const float uvy = -0.5f * ys + 0.5f;
	// TODO Could use bicubic interpolation when the image is sampled at lower resolution than voxels
	const float h = get_pixel_repeat_linear(im, uvx * norm_x, uvy * norm_y, im.get_width(), im.get_height());
	return sd - m * h;
}

inline math::Interval sdf_sphere_heightmap(
		math::Interval x,
		math::Interval y,
		math::Interval z,
		float r,
		float m,
		const ImageRangeGrid *im_range,
		float norm_x,
		float norm_y
) {
	using namespace math;

	const Interval d = get_length(x, y, z) + 0.0001f;
	const Interval sd = d - r;
	// TODO There is a discontinuity here due to the optimization done in the regular function
	// Not sure yet how to implement it here. Worst case scenario, we remove it

	const Interval nx = x / d;
	const Interval ny = y / d;
	const Interval nz = z / d;

	const Interval ys = skew3(ny);
	const Interval uvy = -0.5f * ys + 0.5f;

	// atan2 returns results between -PI and PI but sometimes the angle can wrap, we have to account for this
	OptionalInterval atan_r1;
	const Interval atan_r0 = atan2(nz, nx, &atan_r1);

	Interval h;
	{
		const Interval uvx = -atan_r0 * zylann::math::INV_TAU<float> + 0.5f;
		h = im_range->get_range_repeat(uvx * norm_x, uvy * norm_y);
	}
	if (atan_r1.valid) {
		const Interval uvx = -atan_r1.value * zylann::math::INV_TAU<float> + 0.5f;
		h.add_interval(im_range->get_range_repeat(uvx * norm_x, uvy * norm_y));
	}

	return sd - m * h;
}

void register_image_nodes(Span<NodeType> types) {
	using namespace math;

	{
		enum Filter : uint32_t { FILTER_NEAREST = 0, FILTER_BILINEAR };
		struct Params {
			const Image *image;
			const ImageRangeGrid *image_range_grid;
			Filter filter;
		};
		NodeType &t = types[VoxelGraphFunction::NODE_IMAGE_2D];
		t.name = "Image";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(NodeType::Param("image", Image::get_class_static(), nullptr));

		t.params.push_back(NodeType::Param("filter", Variant::INT, FILTER_NEAREST));
		NodeType::Param &filter_param = t.params.back();
		filter_param.enum_items.push_back("Nearest");
		filter_param.enum_items.push_back("Bilinear");

		t.compile_func = [](CompileContext &ctx) {
			Ref<Image> image = ctx.get_param(0);
			if (image.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(Image::get_class_static())));
				return;
			}
			if (image->is_compressed()) {
				ctx.make_error(String(ZN_TTR("{0} has a compressed format, this is not supported"))
									   .format(varray(Image::get_class_static())));
				return;
			}
			if (image->is_empty()) {
				ctx.make_error(String(ZN_TTR("{0} is empty").format(varray(Image::get_class_static()))));
				return;
			}
			ImageRangeGrid *im_range = ZN_NEW(ImageRangeGrid);
			im_range->generate(**image);
			Params p;
			p.image = *image;
			p.image_range_grid = im_range;
			p.filter = static_cast<Filter>(static_cast<int>(ctx.get_param(1)));
			ctx.set_params(p);
			ctx.add_delete_cleanup(im_range);
		};
		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_IMAGE_2D");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			const Image &im = *p.image;
			// Cache image size to reduce API calls in GDExtension
			const int w = im.get_width();
			const int h = im.get_height();
#ifdef DEBUG_ENABLED
			if (w == 0 || h == 0) {
				ZN_PRINT_ERROR_ONCE("Image is empty");
				return;
			}
#endif
			// TODO Optimized path for most used formats, `get_pixel` is kinda slow
			if (p.filter == FILTER_NEAREST) {
				for (uint32_t i = 0; i < out.size; ++i) {
					out.data[i] = get_pixel_repeat(im, x.data[i], y.data[i], w, h);
				}
			} else {
				for (uint32_t i = 0; i < out.size; ++i) {
					out.data[i] = get_pixel_repeat_linear(im, x.data[i], y.data[i], w, h);
				}
			}
		};
		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Params p = ctx.get_params<Params>();
			if (p.filter == FILTER_NEAREST) {
				ctx.set_output(0, p.image_range_grid->get_range_repeat(x, y));
			} else {
				ctx.set_output(0, p.image_range_grid->get_range_repeat({ x.min, x.max + 1 }, { y.min, y.max + 1 }));
			}
		};
	}
	{
		struct Params {
			float radius;
			float factor;
			float min_height;
			float max_height;
			float norm_x;
			float norm_y;
			const Image *image;
			const ImageRangeGrid *image_range_grid;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_SDF_SPHERE_HEIGHTMAP];
		t.name = "SdfSphereHeightmap";
		t.category = CATEGORY_SDF;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("sdf"));
		t.params.push_back(NodeType::Param("image", Image::get_class_static(), nullptr));
		t.params.push_back(NodeType::Param("radius", Variant::FLOAT, 10.f));
		t.params.push_back(NodeType::Param("factor", Variant::FLOAT, 1.f));

		t.compile_func = [](CompileContext &ctx) {
			Ref<Image> image = ctx.get_param(0);
			if (image.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(Image::get_class_static())));
				return;
			}
			if (image->is_compressed()) {
				ctx.make_error(String(ZN_TTR("{0} has a compressed format, this is not supported"))
									   .format(varray(Image::get_class_static())));
				return;
			}
			ImageRangeGrid *im_range = ZN_NEW(ImageRangeGrid);
			im_range->generate(**image);
			const float factor = ctx.get_param(2);
			const Interval range = im_range->get_range() * factor;
			Params p;
			p.min_height = range.min;
			p.max_height = range.max;
			p.image = *image;
			p.image_range_grid = im_range;
			p.radius = ctx.get_param(1);
			p.factor = factor;
			p.norm_x = image->get_width();
			p.norm_y = image->get_height();
			ctx.set_params(p);
			ctx.add_delete_cleanup(im_range);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_SDF_SPHERE_HEIGHTMAP");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			// TODO Allow to use bilinear filtering?
			const Params p = ctx.get_params<Params>();
			const Image &im = *p.image;
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = sdf_sphere_heightmap(
						x.data[i],
						y.data[i],
						z.data[i],
						p.radius,
						p.factor,
						im,
						p.min_height,
						p.max_height,
						p.norm_x,
						p.norm_y
				);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Interval z = ctx.get_input(2);
			const Params p = ctx.get_params<Params>();
			ctx.set_output(
					0, sdf_sphere_heightmap(x, y, z, p.radius, p.factor, p.image_range_grid, p.norm_x, p.norm_y)
			);
		};
	}
	{
		// Starfall: a painted mask on a cube-sphere (SparseMaskData), sampled at the direction of (x, y, z)
		struct Params {
			const SparseMaskData *mask;
		};
		NodeType &t = types[VoxelGraphFunction::NODE_SPARSE_MASK];
		t.name = "SparseMask";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(NodeType::Param("tiles", Image::get_class_static(), nullptr));
		t.compile_func = [](CompileContext &ctx) {
			Ref<Image> image = ctx.get_param(0);
			if (image.is_null() || image->get_format() != Image::FORMAT_L8 ||
				image->get_width() != SparseMaskData::ENTRY) {
				ctx.make_error(String(ZN_TTR("SparseMask: tiles must be an L8 image, one tile entry per row")));
				return;
			}
			const PackedByteArray bytes = image->get_data();
			SparseMaskData *mask = ZN_NEW(SparseMaskData);
			if (!mask->load(bytes.ptr(), image->get_height())) {
				ZN_DELETE(mask);
				ctx.make_error(String(ZN_TTR("SparseMask: malformed tiles")));
				return;
			}
			Params p;
			p.mask = mask;
			ctx.set_params(p);
			ctx.add_delete_cleanup(mask);
		};
		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_SPARSE_MASK");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = p.mask->sample(x.data[i], y.data[i], z.data[i]);
			}
		};
		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			ctx.set_output(0, math::Interval(0.f, 1.f));
		};
	}
	{
		// Starfall: the sites on a body (SiteFieldData): one of pad, fill floor, cut weight, fill weight at (x, y, z)
		struct Params {
			const SiteFieldData *sites;
			int output;
		};
		NodeType &t = types[VoxelGraphFunction::NODE_SITE_FIELD];
		t.name = "SiteField";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(NodeType::Param("sites", Image::get_class_static(), nullptr));
		t.params.push_back(NodeType::Param("output", Variant::INT, 0));
		t.compile_func = [](CompileContext &ctx) {
			Ref<Image> image = ctx.get_param(0);
			if (image.is_null() || image->get_format() != Image::FORMAT_RF || image->get_width() != SiteFieldData::ROW) {
				ctx.make_error(String(ZN_TTR("SiteField: sites must be an RF image, ROW floats per row")));
				return;
			}
			const PackedByteArray bytes = image->get_data();
			SiteFieldData *sites = ZN_NEW(SiteFieldData);
			if (!sites->load(reinterpret_cast<const float *>(bytes.ptr()), image->get_height())) {
				ZN_DELETE(sites);
				ctx.make_error(String(ZN_TTR("SiteField: malformed sites")));
				return;
			}
			Params p;
			p.sites = sites;
			p.output = int(ctx.get_param(1));
			ctx.set_params(p);
			ctx.add_delete_cleanup(sites);
		};
		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_SITE_FIELD");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = p.sites->sample(x.data[i], y.data[i], z.data[i], p.output);
			}
		};
		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Params p = ctx.get_params<Params>();
			ctx.set_output(0, p.sites->range(ctx.get_input(0), ctx.get_input(1), ctx.get_input(2), p.output));
		};
	}
	{
		// Starfall: the structures carved into the ground (CarveFieldData): −distance to the nearest envelope, or NONE
		struct Params {
			const CarveFieldData *carves;
		};
		NodeType &t = types[VoxelGraphFunction::NODE_CARVE_FIELD];
		t.name = "CarveField";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(NodeType::Param("index", Image::get_class_static(), nullptr));
		t.params.push_back(NodeType::Param("bricks", Image::get_class_static(), nullptr));
		t.compile_func = [](CompileContext &ctx) {
			Ref<Image> index = ctx.get_param(0);
			Ref<Image> bricks = ctx.get_param(1);
			if (index.is_null() || index->get_format() != Image::FORMAT_RF || index->get_width() != CarveFieldData::ROW ||
					bricks.is_null() || bricks->get_format() != Image::FORMAT_RH || bricks->get_width() != 512) {
				ctx.make_error(String(ZN_TTR("CarveField: index must be RF 16 wide, bricks RH 512 wide")));
				return;
			}
			const PackedByteArray ib = index->get_data();
			const PackedByteArray bb = bricks->get_data();
			CarveFieldData *carves = ZN_NEW(CarveFieldData);
			if (!carves->load(reinterpret_cast<const float *>(ib.ptr()), index->get_width() * index->get_height(),
						reinterpret_cast<const uint16_t *>(bb.ptr()), bricks->get_height())) {
				ZN_DELETE(carves);
				ctx.make_error(String(ZN_TTR("CarveField: malformed carves")));
				return;
			}
			Params p;
			p.carves = carves;
			ctx.set_params(p);
			ctx.add_delete_cleanup(carves);
		};
		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_CARVE_FIELD");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = p.carves->sample(x.data[i], y.data[i], z.data[i]);
			}
		};
		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Params p = ctx.get_params<Params>();
			ctx.set_output(0, p.carves->range(ctx.get_input(0), ctx.get_input(1), ctx.get_input(2)));
		};
	}
}

} // namespace zylann::voxel::pg
