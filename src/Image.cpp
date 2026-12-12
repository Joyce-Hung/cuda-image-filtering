#include "Image.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {

std::size_t pixelCount(int width, int height)
{
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("Image dimensions must be positive.");

    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    if (w > std::numeric_limits<std::size_t>::max() / h)
        throw std::overflow_error("Image dimensions overflow.");
    return w * h;
}

// Read one token in the ASCII header, leaving its terminating delimiter
// unread. Comments are permitted between header tokens.
std::string readToken(std::istream& file)
{
    for (;;) {
        file >> std::ws;
        if (file.peek() != '#')
            break;
        file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }

    std::string token;
    while (file) {
        const int c = file.peek();
        if (c == std::char_traits<char>::eof() ||
            std::isspace(static_cast<unsigned char>(c)) || c == '#')
            break;
        token.push_back(static_cast<char>(file.get()));
    }
    if (token.empty())
        throw std::runtime_error("Invalid or incomplete PGM header.");
    return token;
}

int positiveNumber(const std::string& token)
{
    for (char c : token) {
        if (c < '0' || c > '9')
            throw std::runtime_error("Invalid integer in PGM header.");
    }
    std::size_t end = 0;
    const int value = std::stoi(token, &end);
    if (end != token.size() || value <= 0)
        throw std::runtime_error("Invalid positive integer in PGM header.");
    return value;
}

} // namespace

Image::Image(int width, int height, float initialValue)
    : width_(width), height_(height),
      pixels_(pixelCount(width, height), initialValue)
{
}

Image Image::loadPGM(const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open input image: " + filename);

    if (readToken(file) != "P5")
        throw std::runtime_error("Only binary P5 PGM images are supported.");

    const int width = positiveNumber(readToken(file));
    const int height = positiveNumber(readToken(file));
    const int maxValue = positiveNumber(readToken(file));
    if (maxValue > 255)
        throw std::runtime_error("Only 8-bit PGM samples are supported.");

    // Consume the delimiter after maxval, but NOT arbitrary whitespace:
    // the first binary pixel could itself be a newline, space, or '#'.
    const int separator = file.get();
    if (separator == std::char_traits<char>::eof() ||
        !std::isspace(static_cast<unsigned char>(separator)))
        throw std::runtime_error("Missing PGM raster delimiter.");
    if (separator == '\r' && file.peek() == '\n')
        file.get(); // Accept a CRLF header.

    Image image(width, height);
    if (image.size() >
        static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("Image is too large to read.");

    std::vector<std::uint8_t> raw(image.size());
    file.read(reinterpret_cast<char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
    if (!file)
        throw std::runtime_error("Truncated PGM image: " + filename);

    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] > maxValue)
            throw std::runtime_error("PGM sample exceeds maxval.");
        image.data()[i] = static_cast<float>(raw[i]) /
                          static_cast<float>(maxValue);
    }
    return image;
}

void Image::savePGM(const std::string& filename) const
{
    std::vector<std::uint8_t> raw(size());
    for (std::size_t i = 0; i < size(); ++i) {
        const float pixel = pixels_[i];
        if (!std::isfinite(pixel))
            throw std::runtime_error("Cannot save a non-finite pixel.");
        raw[i] = static_cast<std::uint8_t>(
            std::lround(std::clamp(pixel, 0.0f, 1.0f) * 255.0f));
    }

    if (raw.size() >
        static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("Image is too large to write.");

    std::ofstream file(filename, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open output image: " + filename);

    file << "P5\n" << width_ << ' ' << height_ << "\n255\n";
    file.write(reinterpret_cast<const char*>(raw.data()),
               static_cast<std::streamsize>(raw.size()));
    file.close();
    if (!file)
        throw std::runtime_error("Failed to write image: " + filename);
}
