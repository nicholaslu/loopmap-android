#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace lm {
struct Rgb { int w = 0, h = 0; std::vector<uint8_t> px; };  // h x w x 3
Rgb load_jpeg(const std::string& path);                     // EXIF orientation applied; throws
Rgb resize_bicubic(const Rgb& in, int w, int h);            // same pixels as Pillow's BICUBIC
void network_size(int w, int h, int long_side, int* nw, int* nh);
}  // namespace lm
