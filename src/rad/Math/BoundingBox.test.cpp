#include <rad/Math/BoundingBox.h>

#include <gtest/gtest.h>

#include <concepts>

static_assert(std::same_as<rad::AABB2f, rad::AABB2<float>>);
static_assert(std::same_as<rad::AABB3f, rad::AABB3<float>>);

TEST(AABB2, ConstructionAndGeometryQueries)
{
    const rad::AABB2f bounds{{4.0f, -2.0f}, {-3.0f, 5.0f}};

    {
        // Construction orders corners and exposes the expected extent and corner.
        EXPECT_TRUE(bounds.MinCorner().Coordinates().isApprox(rad::Vector2f{-3.0f, -2.0f}));
        EXPECT_TRUE(bounds.MaxCorner().Coordinates().isApprox(rad::Vector2f{4.0f, 5.0f}));
        EXPECT_TRUE(bounds.Diagonal().isApprox(rad::Vector2f{7.0f, 7.0f}));
        EXPECT_FLOAT_EQ(bounds.Area(), 49.0f);
        EXPECT_EQ(bounds.MaxExtentAxisIndex(), 1);
        EXPECT_TRUE(bounds.Corner(3).Coordinates().isApprox(rad::Vector2f{4.0f, 5.0f}));
    }
    {
        // Two-dimensional queries use the same closed-boundary semantics as 3D.
        EXPECT_TRUE(rad::Inside(rad::Point2f{4.0f, 5.0f}, bounds));
        EXPECT_FALSE(rad::InsideExclusive(rad::Point2f{4.0f, 5.0f}, bounds));
        EXPECT_TRUE(
            bounds.ClosestPoint({10.0f, 0.0f}).Coordinates().isApprox(rad::Vector2f{4.0f, 0.0f}));
        EXPECT_FLOAT_EQ(rad::DistanceSquared(rad::Point2f{7.0f, 9.0f}, bounds), 25.0f);
    }
}

TEST(AABB3, ConstructionAndGeometryQueries)
{
    const rad::AABB3d bounds{{1.0, 2.0, 3.0}, {5.0, 8.0, 7.0}};

    {
        // Extent measurements and indexed queries follow corner order.
        EXPECT_TRUE(bounds.Diagonal().isApprox(rad::Vector3d{4.0, 6.0, 4.0}));
        EXPECT_DOUBLE_EQ(bounds.SurfaceArea(), 128.0);
        EXPECT_DOUBLE_EQ(bounds.Volume(), 96.0);
        EXPECT_EQ(bounds.MaxExtentAxisIndex(), 1);
        EXPECT_TRUE(bounds.Corner(5).Coordinates().isApprox(rad::Vector3d{5.0, 2.0, 7.0}));
    }
    {
        // Sampling and normalized coordinates are inverse operations.
        const rad::Vector3d amount{0.5, 0.25, 0.75};
        const rad::Point3d sample = bounds.Lerp(amount);
        EXPECT_TRUE(sample.Coordinates().isApprox(rad::Vector3d{3.0, 3.5, 6.0}));
        EXPECT_TRUE(bounds.NormalizedOffset(sample).isApprox(amount));
        EXPECT_TRUE(bounds.Center().Coordinates().isApprox(rad::Vector3d{3.0, 5.0, 5.0}));
    }
    {
        // Zero-width axes are not normalized; non-zero axes still are.
        const rad::AABB3d slab{{2.0, 3.0, 4.0}, {2.0, 5.0, 6.0}};
        EXPECT_TRUE(
            slab.NormalizedOffset({2.0, 4.0, 5.0}).isApprox(rad::Vector3d{0.0, 0.5, 0.5}));
    }
}

TEST(AABB3, EmptyAndDegenerateSemantics)
{
    const rad::AABB3f empty;
    const rad::AABB3f point{{2.0f, 3.0f, 4.0f}};

    {
        // A non-positive extent is empty; inverted corners are degenerate.
        EXPECT_TRUE(empty.IsEmpty());
        EXPECT_TRUE(empty.IsDegenerate());
        EXPECT_TRUE(point.IsEmpty());
        EXPECT_FALSE(point.IsDegenerate());
    }
    {
        // A default-empty box is a neutral union value.
        const rad::AABB3f fromPoint = rad::Union(empty, point.MinCorner());
        EXPECT_TRUE(fromPoint.MinCorner().Coordinates().isApprox(point.MinCorner().Coordinates()));
        EXPECT_TRUE(fromPoint.MaxCorner().Coordinates().isApprox(point.MaxCorner().Coordinates()));
    }
    {
        // Numeric conversions preserve ordinary boxes but safely retain empty state.
        const rad::AABB2f converted{rad::AABB2i{{-2, 3}, {4, 5}}};
        const rad::AABB2f convertedEmpty{rad::AABB2d{}};
        EXPECT_TRUE(converted.MinCorner().Coordinates().isApprox(rad::Vector2f{-2.0f, 3.0f}));
        EXPECT_TRUE(convertedEmpty.IsEmpty());
    }
}

TEST(AABB3, SetOperationsAndContainment)
{
    const rad::AABB3f first{{0.0f, 0.0f, 0.0f}, {2.0f, 2.0f, 2.0f}};
    const rad::AABB3f second{{1.0f, 1.0f, 1.0f}, {3.0f, 3.0f, 3.0f}};

    {
        // Union, intersection, and expansion preserve the expected closed extents.
        EXPECT_EQ(rad::Union(first, second),
                  rad::AABB3f({0.0f, 0.0f, 0.0f}, {3.0f, 3.0f, 3.0f}));
        EXPECT_EQ(rad::Intersect(first, second),
                  rad::AABB3f({1.0f, 1.0f, 1.0f}, {2.0f, 2.0f, 2.0f}));
        EXPECT_EQ(rad::Expand(first, 1.0f),
                  rad::AABB3f({-1.0f, -1.0f, -1.0f}, {3.0f, 3.0f, 3.0f}));
    }
    {
        // Boundary contact counts as overlap and inclusive containment.
        const rad::AABB3f touching{{2.0f, 1.0f, 1.0f}, {4.0f, 1.5f, 1.5f}};
        const rad::AABB3f inner{{0.5f, 0.5f, 0.5f}, {1.5f, 1.5f, 1.5f}};
        EXPECT_TRUE(rad::Overlaps(first, touching));
        EXPECT_TRUE(rad::Inside(rad::Point3f{2.0f, 2.0f, 2.0f}, first));
        EXPECT_FALSE(rad::InsideExclusive(rad::Point3f{2.0f, 2.0f, 2.0f}, first));
        EXPECT_TRUE(rad::Inside(inner, first));
    }
    {
        // A disjoint intersection is represented as an inverted empty box.
        const rad::AABB3f disjoint = rad::Intersect(
            first, rad::AABB3f{{4.0f, 4.0f, 4.0f}, {5.0f, 5.0f, 5.0f}});
        EXPECT_TRUE(disjoint.IsEmpty());
        EXPECT_TRUE(disjoint.IsDegenerate());
    }
}

TEST(AABB3, DistanceAndBoundingSphere)
{
    const rad::AABB3f bounds{{-1.0f, -2.0f, -3.0f}, {1.0f, 2.0f, 3.0f}};
    const rad::Point3f outside{4.0f, 5.0f, 3.0f};

    {
        // Distance is zero inside the box and otherwise uses the closest point.
        EXPECT_TRUE(bounds.ClosestPoint(outside).Coordinates().isApprox(
            rad::Vector3f{1.0f, 2.0f, 3.0f}));
        EXPECT_FLOAT_EQ(rad::DistanceSquared(outside, bounds), 18.0f);
        EXPECT_FLOAT_EQ(rad::Distance(rad::Point3f{0.0f, 0.0f, 0.0f}, bounds), 0.0f);
    }
    {
        // The sphere encloses every corner of a non-empty box.
        rad::Point3f center;
        float radius = 0.0f;
        bounds.BoundingSphere(center, radius);
        EXPECT_TRUE(center.Coordinates().isZero());
        EXPECT_FLOAT_EQ(radius, std::sqrt(14.0f));
    }
}
