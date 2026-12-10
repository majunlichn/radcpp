#include <rad/Math/Shapes3D.h>

#include <gtest/gtest.h>

#include <cmath>
#include <concepts>

static_assert(std::same_as<rad::Spheref, rad::Sphere<float>>);
static_assert(std::same_as<rad::Diskd, rad::Disk<double>>);
static_assert(std::same_as<rad::Cylinderf, rad::Cylinder<float>>);
static_assert(std::same_as<rad::Triangled, rad::Triangle<double>>);

TEST(Sphere, GeometryQueries)
{
    const rad::Sphered sphere{{1.0, -2.0, 3.0}, 2.0};

    EXPECT_DOUBLE_EQ(sphere.SurfaceArea(), 16.0 * rad::Pi<double>);
    EXPECT_DOUBLE_EQ(sphere.Volume(), 32.0 * rad::Pi<double> / 3.0);
    EXPECT_TRUE(sphere.Contains({3.0, -2.0, 3.0}));
    EXPECT_FALSE(sphere.Contains({3.1, -2.0, 3.0}));
    EXPECT_EQ(sphere.Bounds(), rad::AABB3d({-1.0, -4.0, 1.0}, {3.0, 0.0, 5.0}));
}

TEST(Sphere, RayIntersectionSelectsNearestValidRoot)
{
    const rad::Spheref sphere{{0.0f, 0.0f, 0.0f}, 1.0f};
    const rad::Rayf outside{{0.0f, 0.0f, -3.0f}, {0.0f, 0.0f, 2.0f}};
    const rad::Rayf inside{{0.0f, 0.0f, 0.0f}, rad::Vector3f::UnitX()};

    {
        // Unnormalized ray directions still report the ray parameter as distance.
        const auto intersection = sphere.Intersect(outside);
        ASSERT_TRUE(intersection);
        EXPECT_FLOAT_EQ(intersection->distance, 1.0f);
        EXPECT_TRUE(intersection->point.Coordinates().isApprox(rad::Vector3f{0.0f, 0.0f, -1.0f}));
        EXPECT_TRUE(intersection->normal.Coordinates().isApprox(-rad::Vector3f::UnitZ()));
    }
    {
        // Rays starting inside leave through the forward root.
        const auto intersection = sphere.Intersect(inside);
        ASSERT_TRUE(intersection);
        EXPECT_FLOAT_EQ(intersection->distance, 1.0f);
        EXPECT_TRUE(intersection->normal.Coordinates().isApprox(rad::Vector3f::UnitX()));
    }
    {
        // Parameter bounds and misses do not produce intersections.
        EXPECT_FALSE(sphere.Intersect(outside, 0.0f, 0.9f).has_value());
        EXPECT_FALSE(sphere.Intersect(
            rad::Rayf{{2.0f, 0.0f, -3.0f}, rad::Vector3f::UnitZ()}));
        EXPECT_FALSE(sphere.Intersects(
            rad::Rayf{{0.0f, 0.0f, -3.0f}, rad::Vector3f::Zero()}));
    }
}

TEST(Triangle, GeometryQueriesAndBarycentricEvaluation)
{
    const rad::Triangled triangle{
        {0.0, 0.0, 0.0},
        {2.0, 0.0, 0.0},
        {0.0, 1.0, 1.0},
    };

    EXPECT_DOUBLE_EQ(triangle.Area(), std::sqrt(2.0));
    EXPECT_EQ(triangle.Bounds(), rad::AABB3d({0.0, 0.0, 0.0}, {2.0, 1.0, 1.0}));
    EXPECT_TRUE(triangle.Barycentric({0.25, 0.25, 0.5}).Coordinates().isApprox(
        rad::Vector3d{0.5, 0.5, 0.5}));
}

TEST(Disk, GeometryAndRayIntersection)
{
    const rad::Diskd disk{{1.0, 2.0, 3.0}, 2.0, 0.5};

    {
        // Annular measurements and planar bounds preserve the center plane.
        EXPECT_DOUBLE_EQ(disk.Area(), 3.75 * rad::Pi<double>);
        EXPECT_EQ(disk.Bounds(), rad::AABB3d({-1.0, 0.0, 3.0}, {3.0, 4.0, 3.0}));
    }
    {
        // The disk is hit from either side, including by unnormalized ray directions.
        const auto front = disk.Intersect(
            rad::Rayd{{2.0, 2.0, 5.0}, {0.0, 0.0, -2.0}});
        ASSERT_TRUE(front);
        EXPECT_DOUBLE_EQ(front->distance, 1.0);
        EXPECT_TRUE(front->point.Coordinates().isApprox(rad::Vector3d{2.0, 2.0, 3.0}));
        EXPECT_TRUE(front->normal.Coordinates().isApprox(rad::Vector3d::UnitZ()));
    }
    {
        // The inner hole, outer boundary, parallel rays, and distance bounds reject hits.
        EXPECT_FALSE(disk.Intersects(
            rad::Rayd{{1.0, 2.0, 5.0}, -rad::Vector3d::UnitZ()}));
        EXPECT_FALSE(disk.Intersects(
            rad::Rayd{{4.0, 2.0, 5.0}, -rad::Vector3d::UnitZ()}));
        EXPECT_FALSE(disk.Intersects(
            rad::Rayd{{1.0, 2.0, 5.0}, rad::Vector3d::UnitX()}));
        EXPECT_FALSE(disk.Intersects(
            rad::Rayd{{2.0, 2.0, 1.0}, rad::Vector3d::UnitZ()}, 2.0, 2.0));
    }
}

TEST(Cylinder, GeometryAndRayIntersection)
{
    const rad::Cylinderf cylinder{{1.0f, 2.0f, 3.0f}, 2.0f, 4.0f};

    {
        // Area and bounds describe the finite lateral surface.
        EXPECT_FLOAT_EQ(cylinder.Area(), 16.0f * rad::Pi<float>);
        EXPECT_EQ(
            cylinder.Bounds(),
            rad::AABB3f({-1.0f, 0.0f, 1.0f}, {3.0f, 4.0f, 5.0f}));
    }
    {
        // A ray that misses the first root above the cylinder can still hit the far side.
        const auto intersection = cylinder.Intersect(
            rad::Rayf{{-2.0f, 2.0f, 6.0f}, {1.0f, 0.0f, -0.8f}});
        ASSERT_TRUE(intersection);
        EXPECT_FLOAT_EQ(intersection->distance, 5.0f);
        EXPECT_TRUE(
            intersection->point.Coordinates().isApprox(rad::Vector3f{3.0f, 2.0f, 2.0f}));
        EXPECT_TRUE(intersection->normal.Coordinates().isApprox(rad::Vector3f::UnitX()));
    }
    {
        // Axial, outside-height, zero-direction, and distance-bound rays miss.
        EXPECT_FALSE(cylinder.Intersects(
            rad::Rayf{{1.0f, 2.0f, 0.0f}, rad::Vector3f::UnitZ()}));
        EXPECT_FALSE(cylinder.Intersects(
            rad::Rayf{{-2.0f, 2.0f, 6.0f}, rad::Vector3f::UnitX()}));
        EXPECT_FALSE(cylinder.Intersects(
            rad::Rayf{{-2.0f, 2.0f, 3.0f}, rad::Vector3f::Zero()}));
        EXPECT_FALSE(cylinder.Intersects(
            rad::Rayf{{-2.0f, 2.0f, 3.0f}, rad::Vector3f::UnitX()}, 0.0f, 0.9f));
    }
}

TEST(Triangle, RayIntersectionHandlesBothWindingDirections)
{
    const rad::Triangled triangle{
        {-1.0, -1.0, 0.0},
        {1.0, -1.0, 0.0},
        {0.0, 1.0, 0.0},
    };

    const rad::Rayd front{{0.0, 0.0, 2.0}, -rad::Vector3d::UnitZ()};
    const rad::Rayd back{{0.0, 0.0, -2.0}, rad::Vector3d::UnitZ()};

    {
        // Hits are accepted from either side while preserving geometric winding.
        const auto frontIntersection = triangle.Intersect(front);
        const auto backIntersection = triangle.Intersect(back);
        ASSERT_TRUE(frontIntersection);
        ASSERT_TRUE(backIntersection);
        EXPECT_DOUBLE_EQ(frontIntersection->distance, 2.0);
        EXPECT_DOUBLE_EQ(backIntersection->distance, 2.0);
        EXPECT_TRUE(frontIntersection->normal.Coordinates().isApprox(rad::Vector3d::UnitZ()));
        EXPECT_TRUE(backIntersection->normal.Coordinates().isApprox(rad::Vector3d::UnitZ()));
    }
    {
        // Rays outside the triangle, parallel rays, and degenerate triangles miss.
        EXPECT_FALSE(triangle.Intersect(
            rad::Rayd{{2.0, 0.0, 2.0}, -rad::Vector3d::UnitZ()}));
        EXPECT_FALSE(triangle.Intersect(
            rad::Rayd{{0.0, 0.0, 2.0}, rad::Vector3d::UnitX()}));

        const rad::Triangled degenerate{
            {0.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {2.0, 0.0, 0.0},
        };
        EXPECT_FALSE(degenerate.Intersect(front));
    }
}
