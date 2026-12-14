// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Compares a rendered image against a reference image, tolerating noise:
// path traced samples differ per pixel between platforms (compilers and
// CPUs round differently, which changes random paths), so both images are
// first averaged over blocks of NxN pixels. Fails if the mean error over
// all blocks, or the fraction of blocks with a large error, is too high.
//
// Usage: fake_owl_imgcmp <image> <reference> [options]
//   --block N        block size for averaging (default 4)
//   --max-mean E     max. mean block error, 0..1 (default 0.005)
//   --bad-error E    block error counted as bad, 0..1 (default 0.1)
//   --max-bad F      max. fraction of bad blocks, 0..1 (default 0.0005)
//   --diff file.png  write a difference image (white: bad blocks)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

struct Image
{
    int width = 0, height = 0;
    std::vector<float> rgb; // 0..1
};

static bool load(const char* fileName, Image& img)
{
    int channels;
    unsigned char* data = stbi_load(fileName, &img.width, &img.height, &channels, 3);
    if (data == nullptr)
    {
        std::fprintf(stderr, "Cannot load %s: %s\n", fileName, stbi_failure_reason());
        return false;
    }

    img.rgb.resize(size_t(img.width) * img.height * 3);
    for (size_t i = 0; i < img.rgb.size(); ++i)
        img.rgb[i] = data[i] / 255.f;

    stbi_image_free(data);
    return true;
}

// Averages blocks of n x n pixels (partial blocks at the borders included)
static Image downsample(const Image& img, int n)
{
    Image result;
    result.width = (img.width + n - 1) / n;
    result.height = (img.height + n - 1) / n;
    result.rgb.assign(size_t(result.width) * result.height * 3, 0.f);

    for (int by = 0; by < result.height; ++by)
    {
        for (int bx = 0; bx < result.width; ++bx)
        {
            float sum[3] = { 0.f, 0.f, 0.f };
            int count = 0;
            for (int y = by * n; y < std::min((by + 1) * n, img.height); ++y)
            {
                for (int x = bx * n; x < std::min((bx + 1) * n, img.width); ++x)
                {
                    for (int c = 0; c < 3; ++c)
                        sum[c] += img.rgb[(size_t(y) * img.width + x) * 3 + c];
                    ++count;
                }
            }
            for (int c = 0; c < 3; ++c)
                result.rgb[(size_t(by) * result.width + bx) * 3 + c] = sum[c] / count;
        }
    }
    return result;
}

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "Usage: %s <image> <reference> [--block N] [--max-mean E]"
                             " [--bad-error E] [--max-bad F] [--diff file.png]\n", argv[0]);
        return 2;
    }

    int block = 4;
    double maxMean = 0.005;
    double badError = 0.1;
    double maxBad = 0.0005;
    const char* diffFile = nullptr;

    for (int i = 3; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (i + 1 >= argc)
        {
            std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
            return 2;
        }
        if (arg == "--block") block = std::atoi(argv[++i]);
        else if (arg == "--max-mean") maxMean = std::atof(argv[++i]);
        else if (arg == "--bad-error") badError = std::atof(argv[++i]);
        else if (arg == "--max-bad") maxBad = std::atof(argv[++i]);
        else if (arg == "--diff") diffFile = argv[++i];
        else
        {
            std::fprintf(stderr, "Unknown option %s\n", arg.c_str());
            return 2;
        }
    }

    Image image, reference;
    if (!load(argv[1], image) || !load(argv[2], reference))
        return 2;

    if (image.width != reference.width || image.height != reference.height)
    {
        std::printf("FAIL: size %dx%d, reference %dx%d\n",
                    image.width, image.height, reference.width, reference.height);
        return 1;
    }

    Image a = downsample(image, block);
    Image b = downsample(reference, block);

    size_t numBlocks = size_t(a.width) * a.height;
    double sumError = 0.0;
    size_t numBad = 0;
    std::vector<unsigned char> diff(numBlocks * 3);

    for (size_t i = 0; i < numBlocks; ++i)
    {
        // Largest error over the color channels
        float error = 0.f;
        for (int c = 0; c < 3; ++c)
            error = std::max(error, std::fabs(a.rgb[i * 3 + c] - b.rgb[i * 3 + c]));

        sumError += error;
        bool bad = error > badError;
        if (bad)
            ++numBad;

        unsigned char v = bad ? 255 : (unsigned char)std::min(255.f, error / float(badError) * 128.f);
        diff[i * 3] = diff[i * 3 + 1] = diff[i * 3 + 2] = v;
    }

    double mean = sumError / numBlocks;
    double badFraction = double(numBad) / numBlocks;
    bool pass = mean <= maxMean && badFraction <= maxBad;

    std::printf("%s: %dx%d, %dx%d blocks: mean error %.5f (max %.5f), bad blocks %.4f%% (max %.4f%%)\n",
                pass ? "PASS" : "FAIL", image.width, image.height, block, block,
                mean, maxMean, badFraction * 100.0, maxBad * 100.0);

    if (diffFile != nullptr)
        stbi_write_png(diffFile, a.width, a.height, 3, diff.data(), a.width * 3);

    return pass ? 0 : 1;
}
