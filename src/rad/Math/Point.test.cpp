#include <rad/Math/Point.h>

#include <gtest/gtest.h>

static_assert(sizeof(rad::Point2f) == sizeof(rad::Vector2f));
static_assert(sizeof(rad::Point3f) == sizeof(rad::Vector3f));
static_assert(!std::same_as<rad::Point3f, rad::Vector3f>);
static_assert(!std::convertible_to<rad::Vector3f, rad::Point3f>);

TEST(Point, ConstructionAndCoordinates)
{
    rad::Point3f point{1.0f, 2.0f, 3.0f};

    EXPECT_FLOAT_EQ(point.x(), 1.0f);
    EXPECT_FLOAT_EQ(point.y(), 2.0f);
    EXPECT_FLOAT_EQ(point.z(), 3.0f);
    EXPECT_FLOAT_EQ(point(2), 3.0f);

    point.x() = 4.0f;
    point(1) = 5.0f;
    EXPECT_TRUE(point.Coordinates().isApprox(rad::Vector3f{4.0f, 5.0f, 3.0f}));
}

TEST(Point, PointVectorArithmetic)
{
    const rad::Point3d from{1.0, 2.0, 3.0};
    const rad::Point3d to{4.0, 6.0, 8.0};
    const rad::Vector3d offset{3.0, 4.0, 5.0};

    const rad::Vector3d difference = to - from;
    const rad::Point3d advanced = from + offset;
    const rad::Point3d advancedFromExpression = from + (offset + offset);
    const rad::Point3d reversed = to - offset;

    EXPECT_TRUE(difference.isApprox(offset));
    EXPECT_TRUE(advanced.Coordinates().isApprox(to.Coordinates()));
    EXPECT_TRUE(
        advancedFromExpression.Coordinates().isApprox(rad::Vector3d{7.0, 10.0, 13.0}));
    EXPECT_TRUE(reversed.Coordinates().isApprox(from.Coordinates()));
}

TEST(Point, Distance)
{
    const rad::Point3d p0{1.0, 2.0, 3.0};
    const rad::Point3d p1{4.0, 6.0, 3.0};

    EXPECT_DOUBLE_EQ(rad::Distance(p0, p1), 5.0);
    EXPECT_DOUBLE_EQ(rad::Distance(p1, p0), 5.0);
    EXPECT_DOUBLE_EQ(rad::DistanceSquared(p0, p1), 25.0);
    EXPECT_DOUBLE_EQ(rad::DistanceSquared(p0, p0), 0.0);
}

TEST(Point, ArbitraryStaticDimension)
{
    const rad::PointN<float, 4> point{1.0f, 2.0f, 3.0f, 4.0f};
    const auto origin = rad::PointN<float, 4>::Zero();

    EXPECT_FLOAT_EQ(point(0), 1.0f);
    EXPECT_FLOAT_EQ(point(3), 4.0f);
    EXPECT_TRUE(origin.Coordinates().isZero());
}
