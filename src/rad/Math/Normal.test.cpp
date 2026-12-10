#include <rad/Math/Normal.h>
#include <rad/Math/Transform3D.h>

#include <gtest/gtest.h>

static_assert(sizeof(rad::Normal3f) == sizeof(rad::Vector3f));
static_assert(!std::same_as<rad::Normal3f, rad::Vector3f>);
static_assert(!std::convertible_to<rad::Vector3f, rad::Normal3f>);

TEST(Normal, ConstructionAndCoordinates)
{
    rad::Normal3f normal{1.0f, 2.0f, 3.0f};

    EXPECT_FLOAT_EQ(normal.x(), 1.0f);
    EXPECT_FLOAT_EQ(normal.y(), 2.0f);
    EXPECT_FLOAT_EQ(normal.z(), 3.0f);
    EXPECT_FLOAT_EQ(normal(2), 3.0f);

    normal.x() = 4.0f;
    normal(1) = 5.0f;
    EXPECT_TRUE(normal.Coordinates().isApprox(rad::Vector3f{4.0f, 5.0f, 3.0f}));
}

TEST(Normal, VectorOperationsPreserveNormalType)
{
    const rad::Normal3d x = rad::Normal3d::UnitX();
    const rad::Normal3d y = rad::Normal3d::UnitY();
    const rad::Normal3d sum = x + y;

    static_assert(std::same_as<decltype(rad::Normalize(sum)), rad::Normal3d>);
    EXPECT_TRUE(
        rad::Normalize(sum).Coordinates().isApprox(
            rad::Vector3d{1.0 / std::sqrt(2.0), 1.0 / std::sqrt(2.0), 0.0}));
    EXPECT_DOUBLE_EQ(rad::Dot(sum, rad::Vector3d{2.0, 3.0, 4.0}), 5.0);
    EXPECT_TRUE((-rad::Normal3d::UnitZ()).Coordinates().isApprox(-rad::Vector3d::UnitZ()));
}

TEST(Normal, TransformUsesNormalMatrix)
{
    const rad::Matrix4d transform = rad::ScaleMatrix(rad::Vector3d{2.0, 4.0, 8.0});
    const rad::Normal3d normal = rad::TransformNormal(transform, rad::Normal3d{1.0, 1.0, 1.0});

    EXPECT_TRUE(normal.Coordinates().isApprox(rad::Vector3d{0.5, 0.25, 0.125}));
}

TEST(Normal, FaceForward)
{
    const rad::Normal3f normal{1.0f, 0.0f, 0.0f};

    static_assert(
        std::same_as<decltype(rad::FaceForward(normal, rad::Vector3f::UnitY())), rad::Normal3f>);
    EXPECT_EQ(rad::FaceForward(normal, rad::Vector3f::UnitX()).x(), 1.0f);
    EXPECT_EQ(rad::FaceForward(normal, -rad::Vector3f::UnitX()).x(), -1.0f);
    EXPECT_EQ(rad::FaceForward(normal, rad::Vector3f::UnitY()).x(), 1.0f);
}
