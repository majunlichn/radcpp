#include <rad/Math/Ray.h>

#include <gtest/gtest.h>

#include <concepts>

static_assert(std::same_as<rad::Rayf, rad::Ray<float>>);
static_assert(std::same_as<rad::Rayd, rad::Ray<double>>);
static_assert(std::same_as<rad::Rayf::Point, rad::Point3f>);
static_assert(std::same_as<rad::Rayf::Vector, rad::Vector3f>);

TEST(Ray, ConstructionAndComponents)
{
    const rad::Point3f origin{1.0f, 2.0f, 3.0f};
    const rad::Vector3f direction{4.0f, 5.0f, 6.0f};
    const rad::Rayf ray{origin, direction};

    EXPECT_TRUE(ray.Origin().Coordinates().isApprox(origin.Coordinates()));
    EXPECT_TRUE(ray.Direction().isApprox(direction));
}

TEST(Ray, EvaluatesPointAtDistance)
{
    const rad::Rayd ray{
        rad::Point3d{1.0, 2.0, 3.0},
        rad::Vector3d{2.0, -4.0, 6.0},
    };

    {
        // Zero distance returns the origin.
        EXPECT_TRUE(ray.At(0.0).Coordinates().isApprox(ray.Origin().Coordinates()));
    }
    {
        // Positive distance advances along the direction.
        EXPECT_TRUE(ray.At(2.0).Coordinates().isApprox(rad::Vector3d{5.0, -6.0, 15.0}));
    }
    {
        // Negative distance evaluates the ray in reverse.
        EXPECT_TRUE(ray.At(-0.5).Coordinates().isApprox(rad::Vector3d{0.0, 4.0, 0.0}));
    }
}
