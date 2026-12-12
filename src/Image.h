#pragma once

#include <cstddef>
#include <string>
#include <vector>

// Grayscale image. Pixels are stored in row-major order as floats in [0, 1].
class Image {
public:
    Image(int width, int height, float initialValue = 0.0f);

    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    std::size_t size() const noexcept { return pixels_.size(); }

    const float* data() const noexcept { return pixels_.data(); }
    float* data() noexcept { return pixels_.data(); }

    // P5 binary PGM, maxval between 1 and 255.
    static Image loadPGM(const std::string& filename);
    void savePGM(const std::string& filename) const;

private:
    int width_;
    int height_;
    std::vector<float> pixels_;
};
