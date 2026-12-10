#pragma once

#include <rad/Math/Matrix.h>
#include <rad/Math/Normal.h>
#include <rad/Core/Result.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <system_error>
#include <utility>

namespace rad
{

// 3D transformations use right-handed rotations, column vectors and radians.
// clip = projection * view * model * point.
// RH view/projection functions look along local -Z; LH variants look along local +Z.
// Choosing LH does not change quaternion rotations, cross products or triangle winding.
// Quaternion products qB * qA apply A first. Rotation inputs must be unit quaternions.
// Eigen quaternion constructors take (w, x, y, z); coeffs() stores (x, y, z, w).
// All functions return owning values. Invalid or unrepresentable inputs throw std::system_error;
// Try functions instead return invalid_argument, argument_out_of_domain or result_out_of_range.
template <typename T>
using Quaternion = Eigen::Quaternion<T>;

using Quaternionf = Quaternion<float>;
using Quaterniond = Quaternion<double>;

enum class ClipDepth
{
    ZeroToOne,
    NegativeOneToOne
};

// x/y are the window coordinates of NDC (-1, -1).
// Positive height preserves the NDC Y direction; negative height reverses it.
// For NDC +Y pointing up on a top-left screen: y = top + h, height = -h.
template <typename T>
struct Viewport
{
    T x = 0;
    T y = 0;
    T width = 1;
    T height = 1;
    T minDepth = 0;
    T maxDepth = 1;
};

using Viewportf = Viewport<float>;
using Viewportd = Viewport<double>;

////////////////////////////////////////////////////////////////////////////////
// Quaternions
////////////////////////////////////////////////////////////////////////////////

// Axis and direction inputs may have any nonzero length.
template <FloatingPoint T, typename Angle>
    requires std::convertible_to<Angle, T>
[[nodiscard]] Quaternion<T> QuaternionFromAxisAngle(Angle angle, const Vector3<T>& axis);
template <FloatingPoint T>
[[nodiscard]] Quaternion<T> QuaternionFromRotationMatrix(const Matrix3<T>& rotation);
template <FloatingPoint T>
[[nodiscard]] Quaternion<T> RotationBetween(const Vector3<T>& from, const Vector3<T>& to);

template <FloatingPoint T>
[[nodiscard]] Quaternion<T> Normalize(const Quaternion<T>& quaternion);
template <FloatingPoint T>
[[nodiscard]] Quaternion<T> Conjugate(const Quaternion<T>& quaternion);
// Inverse is for unit rotation quaternions.
template <FloatingPoint T>
[[nodiscard]] Quaternion<T> Inverse(const Quaternion<T>& quaternion);

// Shortest-path interpolation; t must be in [0, 1]. Results are normalized.
template <FloatingPoint T, typename Interpolation>
    requires std::convertible_to<Interpolation, T>
[[nodiscard]] Quaternion<T> Nlerp(
    const Quaternion<T>& from, const Quaternion<T>& to, Interpolation t);
template <FloatingPoint T, typename Interpolation>
    requires std::convertible_to<Interpolation, T>
[[nodiscard]] Quaternion<T> Slerp(
    const Quaternion<T>& from, const Quaternion<T>& to, Interpolation t);

template <FloatingPoint T>
[[nodiscard]] Matrix3<T> ToRotationMatrix3(const Quaternion<T>& rotation);
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> ToRotationMatrix4(const Quaternion<T>& rotation);
template <FloatingPoint T>
[[nodiscard]] Vector3<T> RotateVector(const Quaternion<T>& rotation, const Vector3<T>& vector);

////////////////////////////////////////////////////////////////////////////////
// Affine transformations
////////////////////////////////////////////////////////////////////////////////

template <FloatingPoint T>
[[nodiscard]] Matrix4<T> TranslationMatrix(const Vector3<T>& translation);
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> ScaleMatrix(const Vector3<T>& scale);
// Returns T * R * S, including negative or zero scale factors.
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> ComposeTRS(
    const Vector3<T>& translation, const Quaternion<T>& rotation, const Vector3<T>& scale);

// These accept affine matrices only. Points use w = 1, directions use w = 0.
template <FloatingPoint T>
[[nodiscard]] Vector3<T> TransformPoint(const Matrix4<T>& transform, const Vector3<T>& point);
template <FloatingPoint T>
[[nodiscard]] Vector3<T> TransformDirection(
    const Matrix4<T>& transform, const Vector3<T>& direction);

// Inverse transpose of the linear 3x3 block. Normals are NOT normalized automatically.
// For batches, compute NormalMatrix once and multiply each normal by it.
template <FloatingPoint T>
[[nodiscard]] Matrix3<T> NormalMatrix(const Matrix4<T>& transform);
template <FloatingPoint T>
[[nodiscard]] Result<Matrix3<T>> TryNormalMatrix(const Matrix4<T>& transform);
template <FloatingPoint T>
[[nodiscard]] Vector3<T> TransformNormal(const Matrix4<T>& transform, const Vector3<T>& normal);
template <FloatingPoint T>
[[nodiscard]] Normal3<T> TransformNormal(
    const Matrix4<T>& transform, const Normal3<T>& normal);

////////////////////////////////////////////////////////////////////////////////
// View and projection matrices
////////////////////////////////////////////////////////////////////////////////

// World -> view; the eye maps to the origin. RH looks along local -Z, LH along local +Z.
// up need not be normalized, but must not be parallel to target - eye.
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> LookAtRH(
    const Vector3<T>& eye, const Vector3<T>& target, const Vector3<T>& up);
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> LookAtLH(
    const Vector3<T>& eye, const Vector3<T>& target, const Vector3<T>& up);

// fovY is the vertical field of view in (0, Pi). aspect > 0; 0 < zNear < zFar.
// Depth range is explicit; no implicit Vulkan Y flip or reversed-Z.
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> PerspectiveRH(T fovY, T aspect, T zNear, T zFar, ClipDepth depth);
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> PerspectiveLH(T fovY, T aspect, T zNear, T zFar, ClipDepth depth);
// Off-center perspective bounds on the near plane: left < right, bottom < top.
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> FrustumRH(
    T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth);
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> FrustumLH(
    T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth);
// Orthographic distances satisfy 0 <= zNear < zFar.
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> OrthographicRH(
    T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth);
template <FloatingPoint T>
[[nodiscard]] Matrix4<T> OrthographicLH(
    T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth);

////////////////////////////////////////////////////////////////////////////////
// Projection and unprojection
////////////////////////////////////////////////////////////////////////////////

// Includes the homogeneous divide. Does not clip: off-screen and behind-camera points are valid.
// w must be nonzero and the result representable. Unproject takes an already inverted matrix.
template <FloatingPoint T>
[[nodiscard]] Vector3<T> ProjectToNdc(const Matrix4<T>& worldToClip, const Vector3<T>& point);
template <FloatingPoint T>
[[nodiscard]] Vector3<T> UnprojectFromNdc(const Matrix4<T>& clipToWorld, const Vector3<T>& ndc);
template <FloatingPoint T>
[[nodiscard]] Result<Vector3<T>> TryProjectToNdc(
    const Matrix4<T>& worldToClip, const Vector3<T>& point);
template <FloatingPoint T>
[[nodiscard]] Result<Vector3<T>> TryUnprojectFromNdc(
    const Matrix4<T>& clipToWorld, const Vector3<T>& ndc);

// Window coordinates are continuous (no half-pixel offset).
// width > 0, height != 0 and minDepth < maxDepth; results are not clamped.
// window.y = viewport.y + (ndc.y + 1) * viewport.height / 2.
template <FloatingPoint T>
[[nodiscard]] Vector3<T> ProjectToViewport(
    const Matrix4<T>& worldToClip, const Vector3<T>& point, const Viewport<T>& viewport,
    ClipDepth depth);
template <FloatingPoint T>
[[nodiscard]] Vector3<T> UnprojectFromViewport(
    const Matrix4<T>& clipToWorld, const Vector3<T>& point, const Viewport<T>& viewport,
    ClipDepth depth);

////////////////////////////////////////////////////////////////////////////////
// Eigen expression adapters (evaluate once, then call the concrete-value overload)
////////////////////////////////////////////////////////////////////////////////

// Bind input types directly to avoid ambiguity when mixing concrete values and expressions.
template <typename Angle, FloatingPointVector A>
    requires VectorOfSize<A, 3> && std::convertible_to<Angle, typename A::Scalar>
[[nodiscard]] auto QuaternionFromAxisAngle(Angle angle, const A& axis)
{
    using T = typename A::Scalar;
    return QuaternionFromAxisAngle(angle, Vector3<T>(axis));
}

template <FloatingPointMatrix Derived>
    requires SquareMatrix<Derived> && (Derived::RowsAtCompileTime == 3)
[[nodiscard]] auto QuaternionFromRotationMatrix(const Derived& rotation)
{
    return QuaternionFromRotationMatrix(Matrix3<typename Derived::Scalar>(rotation));
}

template <FloatingPointVector A, FloatingPointVector B>
    requires VectorOfSize<A, 3> && VectorOfSize<B, 3> &&
             std::same_as<typename A::Scalar, typename B::Scalar>
[[nodiscard]] auto RotationBetween(const A& from, const B& to)
{
    using V = Vector3<typename A::Scalar>;
    return RotationBetween(V(from), V(to));
}

template <FloatingPointVector Derived>
    requires VectorOfSize<Derived, 3>
[[nodiscard]] auto TranslationMatrix(const Derived& translation)
{
    return TranslationMatrix(Vector3<typename Derived::Scalar>(translation));
}

template <FloatingPointVector Derived>
    requires VectorOfSize<Derived, 3>
[[nodiscard]] auto ScaleMatrix(const Derived& scale)
{
    return ScaleMatrix(Vector3<typename Derived::Scalar>(scale));
}

template <FloatingPoint T, FloatingPointVector V>
    requires VectorOfSize<V, 3> && std::same_as<T, typename V::Scalar>
[[nodiscard]] auto RotateVector(const Quaternion<T>& rotation, const V& vector)
{
    return RotateVector(rotation, Vector3<T>(vector));
}

template <FloatingPoint T, FloatingPointVector Translation, FloatingPointVector ScaleType>
    requires VectorOfSize<Translation, 3> && VectorOfSize<ScaleType, 3> &&
             std::same_as<T, typename Translation::Scalar> &&
             std::same_as<T, typename ScaleType::Scalar>
[[nodiscard]] auto ComposeTRS(
    const Translation& translation, const Quaternion<T>& rotation, const ScaleType& scale)
{
    return ComposeTRS(Vector3<T>(translation), rotation, Vector3<T>(scale));
}

template <FloatingPointMatrix M, FloatingPointVector V>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             VectorOfSize<V, 3> && std::same_as<typename M::Scalar, typename V::Scalar>
[[nodiscard]] auto TransformPoint(const M& transform, const V& point)
{
    using T = typename M::Scalar;
    return TransformPoint(Matrix4<T>(transform), Vector3<T>(point));
}

template <FloatingPointMatrix M, FloatingPointVector V>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             VectorOfSize<V, 3> && std::same_as<typename M::Scalar, typename V::Scalar>
[[nodiscard]] auto TransformDirection(const M& transform, const V& direction)
{
    using T = typename M::Scalar;
    return TransformDirection(Matrix4<T>(transform), Vector3<T>(direction));
}

template <FloatingPointMatrix M, FloatingPointVector V>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             VectorOfSize<V, 3> && std::same_as<typename M::Scalar, typename V::Scalar>
[[nodiscard]] auto TransformNormal(const M& transform, const V& normal)
{
    using T = typename M::Scalar;
    return TransformNormal(Matrix4<T>(transform), Vector3<T>(normal));
}

template <FloatingPointMatrix M, FloatingPoint T>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             std::same_as<typename M::Scalar, T>
[[nodiscard]] Normal3<T> TransformNormal(const M& transform, const Normal3<T>& normal)
{
    return TransformNormal(Matrix4<T>(transform), normal);
}

template <FloatingPointMatrix Derived>
    requires SquareMatrix<Derived> && (Derived::RowsAtCompileTime == 4)
[[nodiscard]] auto NormalMatrix(const Derived& transform)
{
    return NormalMatrix(Matrix4<typename Derived::Scalar>(transform));
}

template <FloatingPointMatrix Derived>
    requires SquareMatrix<Derived> && (Derived::RowsAtCompileTime == 4)
[[nodiscard]] auto TryNormalMatrix(const Derived& transform)
{
    return TryNormalMatrix(Matrix4<typename Derived::Scalar>(transform));
}

template <FloatingPointVector E, FloatingPointVector C, FloatingPointVector U>
    requires VectorOfSize<E, 3> && VectorOfSize<C, 3> && VectorOfSize<U, 3> &&
             std::same_as<typename E::Scalar, typename C::Scalar> &&
             std::same_as<typename E::Scalar, typename U::Scalar>
[[nodiscard]] auto LookAtRH(const E& eye, const C& target, const U& up)
{
    using V = Vector3<typename E::Scalar>;
    return LookAtRH(V(eye), V(target), V(up));
}

template <FloatingPointVector E, FloatingPointVector C, FloatingPointVector U>
    requires VectorOfSize<E, 3> && VectorOfSize<C, 3> && VectorOfSize<U, 3> &&
             std::same_as<typename E::Scalar, typename C::Scalar> &&
             std::same_as<typename E::Scalar, typename U::Scalar>
[[nodiscard]] auto LookAtLH(const E& eye, const C& target, const U& up)
{
    using V = Vector3<typename E::Scalar>;
    return LookAtLH(V(eye), V(target), V(up));
}

template <FloatingPointMatrix M, FloatingPointVector V>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             VectorOfSize<V, 3> && std::same_as<typename M::Scalar, typename V::Scalar>
[[nodiscard]] auto ProjectToNdc(const M& worldToClip, const V& point)
{
    using T = typename M::Scalar;
    return ProjectToNdc(Matrix4<T>(worldToClip), Vector3<T>(point));
}

template <FloatingPointMatrix M, FloatingPointVector V>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             VectorOfSize<V, 3> && std::same_as<typename M::Scalar, typename V::Scalar>
[[nodiscard]] auto UnprojectFromNdc(const M& clipToWorld, const V& ndc)
{
    using T = typename M::Scalar;
    return UnprojectFromNdc(Matrix4<T>(clipToWorld), Vector3<T>(ndc));
}

template <FloatingPointMatrix M, FloatingPointVector V>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             VectorOfSize<V, 3> && std::same_as<typename M::Scalar, typename V::Scalar>
[[nodiscard]] auto TryProjectToNdc(const M& worldToClip, const V& point)
{
    using T = typename M::Scalar;
    return TryProjectToNdc(Matrix4<T>(worldToClip), Vector3<T>(point));
}

template <FloatingPointMatrix M, FloatingPointVector V>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) &&
             VectorOfSize<V, 3> && std::same_as<typename M::Scalar, typename V::Scalar>
[[nodiscard]] auto TryUnprojectFromNdc(const M& clipToWorld, const V& ndc)
{
    using T = typename M::Scalar;
    return TryUnprojectFromNdc(Matrix4<T>(clipToWorld), Vector3<T>(ndc));
}

template <FloatingPointMatrix M, FloatingPointVector V, FloatingPoint T>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) && VectorOfSize<V, 3> &&
             std::same_as<T, typename M::Scalar> && std::same_as<T, typename V::Scalar>
[[nodiscard]] auto ProjectToViewport(
    const M& worldToClip, const V& point, const Viewport<T>& viewport, ClipDepth depth)
{
    return ProjectToViewport(Matrix4<T>(worldToClip), Vector3<T>(point), viewport, depth);
}

template <FloatingPointMatrix M, FloatingPointVector V, FloatingPoint T>
    requires SquareMatrix<M> && (M::RowsAtCompileTime == 4) && VectorOfSize<V, 3> &&
             std::same_as<T, typename M::Scalar> && std::same_as<T, typename V::Scalar>
[[nodiscard]] auto UnprojectFromViewport(
    const M& clipToWorld, const V& point, const Viewport<T>& viewport, ClipDepth depth)
{
    return UnprojectFromViewport(Matrix4<T>(clipToWorld), Vector3<T>(point), viewport, depth);
}

namespace Transform3DDetail
{

enum class Handedness
{
    Right,
    Left
};

template <typename Value>
Value Require(Result<Value> result, const char* operation)
{
    if (!result)
    {
        throw std::system_error(result.error(), operation);
    }
    return std::move(result).value();
}

template <typename Value>
Result<Value> Finite(Value value)
{
    if (!value.allFinite())
    {
        return Failure(std::errc::result_out_of_range);
    }
    return Success(std::move(value));
}

template <typename T>
Result<Vector3<T>> UnitVector(const Vector3<T>& vector)
{
    if (!vector.allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    const T scale = vector.cwiseAbs().maxCoeff();
    if (scale == T{0})
    {
        return Failure(std::errc::argument_out_of_domain);
    }
    // Scaling first avoids overflow/underflow when normalizing finite nonzero inputs.
    const Vector3<T> scaled = vector / scale;
    return Success(Vector3<T>(scaled / scaled.norm()));
}

template <typename T>
Result<Quaternion<T>> UnitQuaternion(const Quaternion<T>& quaternion)
{
    if (!quaternion.coeffs().allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    const T scale = quaternion.coeffs().cwiseAbs().maxCoeff();
    if (scale == T{0})
    {
        return Failure(std::errc::argument_out_of_domain);
    }
    Quaternion<T> result;
    result.coeffs() = quaternion.coeffs() / scale;
    result.normalize();
    return Success(std::move(result));
}

template <typename T>
bool IsUnit(const Quaternion<T>& quaternion)
{
    return quaternion.coeffs().allFinite() &&
           std::abs(quaternion.squaredNorm() - T{1}) <= T{64} * std::numeric_limits<T>::epsilon();
}

template <typename T>
bool IsAffine(const Matrix4<T>& transform)
{
    const Vector4<T> affineRow{T{0}, T{0}, T{0}, T{1}};
    return transform.allFinite() &&
           (transform.row(3).transpose() - affineRow).cwiseAbs().maxCoeff() <=
               T{16} * std::numeric_limits<T>::epsilon();
}

inline bool ValidDepth(ClipDepth depth)
{
    return depth == ClipDepth::ZeroToOne || depth == ClipDepth::NegativeOneToOne;
}

template <typename T>
Result<Quaternion<T>> AxisAngle(T angle, const Vector3<T>& axis)
{
    if (!std::isfinite(angle))
    {
        return Failure(std::errc::invalid_argument);
    }
    auto unit = UnitVector(axis);
    if (!unit)
    {
        return Failure(unit.error());
    }
    return Success(Quaternion<T>(Eigen::AngleAxis<T>(angle, unit.value())));
}

template <typename T>
Result<Quaternion<T>> FromMatrix(const Matrix3<T>& rotation)
{
    const T tolerance = T{64} * std::numeric_limits<T>::epsilon();
    if (!rotation.allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    const Matrix3<T> orthogonality = rotation.transpose() * rotation - Matrix3<T>::Identity();
    const T determinant = rotation.determinant();
    if (!orthogonality.allFinite() || !std::isfinite(determinant) ||
        orthogonality.cwiseAbs().maxCoeff() > tolerance || std::abs(determinant - T{1}) > tolerance)
    {
        return Failure(std::errc::argument_out_of_domain);
    }
    return UnitQuaternion(Quaternion<T>(rotation));
}

template <typename T>
Result<Quaternion<T>> Between(const Vector3<T>& from, const Vector3<T>& to)
{
    auto a = UnitVector(from);
    auto b = UnitVector(to);
    if (!a)
    {
        return Failure(a.error());
    }
    if (!b)
    {
        return Failure(b.error());
    }
    const Vector3<T> cross = a.value().cross(b.value());
    const T sine = cross.stableNorm();
    const T cosine = std::clamp(a.value().dot(b.value()), T{-1}, T{1});
    if (sine == T{0})
    {
        if (cosine >= T{0})
        {
            return Success(Quaternion<T>::Identity());
        }
        // Antiparallel directions have infinitely many rotation axes; choose a stable one.
        const Vector3<T> axis = a.value().unitOrthogonal();
        return AxisAngle(Pi<T>, axis);
    }
    return AxisAngle(std::atan2(sine, cosine), cross);
}

template <typename T>
Result<Quaternion<T>> Interpolate(
    const Quaternion<T>& from, const Quaternion<T>& to, T t, bool spherical)
{
    if (!IsUnit(from) || !IsUnit(to) || !std::isfinite(t) || t < T{0} || t > T{1})
    {
        return Failure(std::errc::invalid_argument);
    }
    if (spherical)
    {
        return UnitQuaternion(Quaternion<T>(from.slerp(t, to)));
    }
    Quaternion<T> end = to;
    if (from.dot(to) < T{0})
    {
        end.coeffs() = -end.coeffs();
    }
    Quaternion<T> result;
    result.coeffs() = (T{1} - t) * from.coeffs() + t * end.coeffs();
    return UnitQuaternion(result);
}

template <typename T>
Result<Matrix3<T>> Rotation3(const Quaternion<T>& rotation)
{
    if (!IsUnit(rotation))
    {
        return Failure(std::errc::invalid_argument);
    }
    return Success(Matrix3<T>(rotation.toRotationMatrix()));
}

template <typename T>
Result<Matrix4<T>> TRS(
    const Vector3<T>& translation, const Quaternion<T>& rotation, const Vector3<T>& scale)
{
    if (!translation.allFinite() || !scale.allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    auto linear = Rotation3(rotation);
    if (!linear)
    {
        return Failure(linear.error());
    }
    Matrix4<T> result = Matrix4<T>::Identity();
    result.template topLeftCorner<3, 3>() = linear.value() * scale.asDiagonal();
    result.template topRightCorner<3, 1>() = translation;
    return Finite(std::move(result));
}

template <typename T>
Result<Vector3<T>> AffineVector(const Matrix4<T>& transform, const Vector3<T>& vector, bool point)
{
    if (!IsAffine(transform) || !vector.allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    Vector3<T> result = transform.template topLeftCorner<3, 3>() * vector;
    if (point)
    {
        result += transform.template topRightCorner<3, 1>();
    }
    return Finite(std::move(result));
}

template <typename T>
Result<Matrix3<T>> Normal(const Matrix4<T>& transform)
{
    if (!IsAffine(transform))
    {
        return Failure(std::errc::invalid_argument);
    }
    const Matrix3<T> linear = transform.template topLeftCorner<3, 3>();
    auto inverse = TryInverse(linear);
    if (!inverse)
    {
        return Failure(inverse.error());
    }
    return Success(Matrix3<T>(inverse.value().transpose()));
}

template <typename T>
Result<Matrix4<T>> View(
    const Vector3<T>& eye, const Vector3<T>& target, const Vector3<T>& up, Handedness handedness)
{
    if (!eye.allFinite() || !target.allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    const Vector3<T> delta = target - eye;
    if (!delta.allFinite())
    {
        return Failure(std::errc::result_out_of_range);
    }
    auto forward = UnitVector(delta);
    auto unitUp = UnitVector(up);
    if (!forward)
    {
        return Failure(forward.error());
    }
    if (!unitUp)
    {
        return Failure(unitUp.error());
    }
    const Vector3<T> viewZ =
        handedness == Handedness::Left ? forward.value() : Vector3<T>(-forward.value());
    const Vector3<T> cross = unitUp.value().cross(viewZ);
    if (cross.norm() <= T{16} * std::numeric_limits<T>::epsilon())
    {
        return Failure(std::errc::argument_out_of_domain);
    }
    const Vector3<T> right = cross.normalized();
    const Vector3<T> correctedUp = viewZ.cross(right);
    Matrix4<T> result = Matrix4<T>::Identity();
    result.template block<1, 3>(0, 0) = right.transpose();
    result.template block<1, 3>(1, 0) = correctedUp.transpose();
    result.template block<1, 3>(2, 0) = viewZ.transpose();
    result(0, 3) = -right.dot(eye);
    result(1, 3) = -correctedUp.dot(eye);
    result(2, 3) = -viewZ.dot(eye);
    return Finite(std::move(result));
}

template <typename T>
bool ValidPlanes(T zNear, T zFar, ClipDepth depth, bool perspective)
{
    return std::isfinite(zNear) && std::isfinite(zFar) &&
           (perspective ? zNear > T{0} : zNear >= T{0}) && zFar > zNear && ValidDepth(depth);
}

template <typename T>
void PerspectiveDepth(Matrix4<T>& result, T zNear, T zFar, ClipDepth depth)
{
    const T ratio = zNear / zFar;
    const T denominator = T{1} - ratio;
    const bool zeroToOne = depth == ClipDepth::ZeroToOne;
    result(2, 2) = -(zeroToOne ? T{1} : T{1} + ratio) / denominator;
    result(2, 3) = -(zeroToOne ? zNear : T{2} * zNear) / denominator;
    result(3, 2) = -T{1};
}

template <typename T>
Result<Matrix4<T>> FiniteProjection(Matrix4<T> result, Handedness handedness)
{
    if (handedness == Handedness::Left)
    {
        // P_LH = P_RH * diag(1, 1, -1, 1): reverse view-space Z, not clip-space depth.
        result.col(2) = -result.col(2);
    }
    if (result(0, 0) == T{0} || result(1, 1) == T{0} || result(2, 2) == T{0} ||
        (result(3, 3) == T{0} && result(2, 3) == T{0}))
    {
        return Failure(std::errc::result_out_of_range);
    }
    return Finite(std::move(result));
}

template <typename T>
Result<Matrix4<T>> Perspective(
    T fovY, T aspect, T zNear, T zFar, ClipDepth depth, Handedness handedness)
{
    if (!ValidPlanes(zNear, zFar, depth, true) || !std::isfinite(fovY) || !std::isfinite(aspect) ||
        fovY <= T{0} || fovY >= Pi<T> || aspect <= T{0})
    {
        return Failure(std::errc::invalid_argument);
    }
    const T cotangent = T{1} / std::tan(fovY / T{2});
    Matrix4<T> result = Matrix4<T>::Zero();
    result(0, 0) = cotangent / aspect;
    result(1, 1) = cotangent;
    PerspectiveDepth(result, zNear, zFar, depth);
    return FiniteProjection(std::move(result), handedness);
}

template <typename T>
Result<Matrix4<T>> BoxProjection(
    T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth, bool perspective,
    Handedness handedness)
{
    if (!ValidPlanes(zNear, zFar, depth, perspective) || !std::isfinite(left) ||
        !std::isfinite(right) || !std::isfinite(bottom) || !std::isfinite(top) || left >= right ||
        bottom >= top)
    {
        return Failure(std::errc::invalid_argument);
    }
    const T width = right - left;
    const T height = top - bottom;
    if (!std::isfinite(width) || !std::isfinite(height))
    {
        return Failure(std::errc::result_out_of_range);
    }
    Matrix4<T> result = Matrix4<T>::Zero();
    const bool zeroToOne = depth == ClipDepth::ZeroToOne;
    if (perspective)
    {
        result(0, 0) = T{2} * (zNear / width);
        result(1, 1) = T{2} * (zNear / height);
        result(0, 2) = right / width + left / width;
        result(1, 2) = top / height + bottom / height;
        PerspectiveDepth(result, zNear, zFar, depth);
    }
    else
    {
        const T distance = zFar - zNear;
        result(0, 0) = T{2} / width;
        result(1, 1) = T{2} / height;
        result(0, 3) = -(right / width + left / width);
        result(1, 3) = -(top / height + bottom / height);
        result(2, 2) = -(zeroToOne ? T{1} : T{2}) / distance;
        result(2, 3) = zeroToOne ? -zNear / distance : -(zFar / distance + zNear / distance);
        result(3, 3) = T{1};
    }
    return FiniteProjection(std::move(result), handedness);
}

template <typename T>
Result<Vector3<T>> HomogeneousPoint(const Matrix4<T>& transform, const Vector3<T>& point)
{
    if (!transform.allFinite() || !point.allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    const Vector4<T> homogeneous = transform * Vector4<T>{point.x(), point.y(), point.z(), T{1}};
    if (!homogeneous.allFinite())
    {
        return Failure(std::errc::result_out_of_range);
    }
    if (homogeneous.w() == T{0})
    {
        return Failure(std::errc::argument_out_of_domain);
    }
    return Finite(Vector3<T>(homogeneous.template head<3>() / homogeneous.w()));
}

template <typename T>
bool ValidViewport(const Viewport<T>& viewport, ClipDepth depth)
{
    return std::isfinite(viewport.x) && std::isfinite(viewport.y) &&
           std::isfinite(viewport.width) && std::isfinite(viewport.height) &&
           std::isfinite(viewport.minDepth) && std::isfinite(viewport.maxDepth) &&
           viewport.width > T{0} && viewport.height != T{0} &&
           viewport.minDepth < viewport.maxDepth &&
           std::isfinite(viewport.maxDepth - viewport.minDepth) && ValidDepth(depth);
}

template <typename T>
Result<Vector3<T>> WindowPoint(
    const Matrix4<T>& transform, const Vector3<T>& point, const Viewport<T>& viewport,
    ClipDepth depth, bool unproject)
{
    if (!ValidViewport(viewport, depth) || !point.allFinite())
    {
        return Failure(std::errc::invalid_argument);
    }
    const T depthSize = viewport.maxDepth - viewport.minDepth;
    const bool zeroToOne = depth == ClipDepth::ZeroToOne;
    Vector3<T> result;
    if (unproject)
    {
        result.x() = T{2} * ((point.x() - viewport.x) / viewport.width) - T{1};
        result.y() = T{2} * ((point.y() - viewport.y) / viewport.height) - T{1};
        const T z = (point.z() - viewport.minDepth) / depthSize;
        result.z() = zeroToOne ? z : T{2} * z - T{1};
        if (!result.allFinite())
        {
            return Failure(std::errc::result_out_of_range);
        }
        return HomogeneousPoint(transform, result);
    }
    auto ndc = HomogeneousPoint(transform, point);
    if (!ndc)
    {
        return Failure(ndc.error());
    }
    result.x() = viewport.x + (ndc.value().x() / T{2} + T{0.5}) * viewport.width;
    result.y() = viewport.y + (ndc.value().y() / T{2} + T{0.5}) * viewport.height;
    const T z = zeroToOne ? ndc.value().z() : ndc.value().z() / T{2} + T{0.5};
    result.z() = viewport.minDepth + z * depthSize;
    return Finite(std::move(result));
}

} // namespace Transform3DDetail

template <FloatingPoint T, typename Angle>
    requires std::convertible_to<Angle, T>
Quaternion<T> QuaternionFromAxisAngle(Angle angle, const Vector3<T>& axis)
{
    return Transform3DDetail::Require(
        Transform3DDetail::AxisAngle(static_cast<T>(angle), axis), "QuaternionFromAxisAngle");
}

template <FloatingPoint T>
Quaternion<T> QuaternionFromRotationMatrix(const Matrix3<T>& rotation)
{
    return Transform3DDetail::Require(
        Transform3DDetail::FromMatrix(rotation), "QuaternionFromRotationMatrix");
}

template <FloatingPoint T>
Quaternion<T> RotationBetween(const Vector3<T>& from, const Vector3<T>& to)
{
    return Transform3DDetail::Require(Transform3DDetail::Between(from, to), "RotationBetween");
}

template <FloatingPoint T>
Quaternion<T> Normalize(const Quaternion<T>& quaternion)
{
    return Transform3DDetail::Require(
        Transform3DDetail::UnitQuaternion(quaternion), "Normalize quaternion");
}

template <FloatingPoint T>
Quaternion<T> Conjugate(const Quaternion<T>& quaternion)
{
    if (!quaternion.coeffs().allFinite())
    {
        throw std::system_error(std::make_error_code(std::errc::invalid_argument), "Conjugate");
    }
    return quaternion.conjugate();
}

template <FloatingPoint T>
Quaternion<T> Inverse(const Quaternion<T>& quaternion)
{
    if (!Transform3DDetail::IsUnit(quaternion))
    {
        throw std::system_error(
            std::make_error_code(std::errc::invalid_argument), "Inverse quaternion");
    }
    return quaternion.conjugate();
}

template <FloatingPoint T, typename Interpolation>
    requires std::convertible_to<Interpolation, T>
Quaternion<T> Nlerp(const Quaternion<T>& from, const Quaternion<T>& to, Interpolation t)
{
    return Transform3DDetail::Require(
        Transform3DDetail::Interpolate(from, to, static_cast<T>(t), false), "Nlerp");
}

template <FloatingPoint T, typename Interpolation>
    requires std::convertible_to<Interpolation, T>
Quaternion<T> Slerp(const Quaternion<T>& from, const Quaternion<T>& to, Interpolation t)
{
    return Transform3DDetail::Require(
        Transform3DDetail::Interpolate(from, to, static_cast<T>(t), true), "Slerp");
}

template <FloatingPoint T>
Matrix3<T> ToRotationMatrix3(const Quaternion<T>& rotation)
{
    return Transform3DDetail::Require(Transform3DDetail::Rotation3(rotation), "ToRotationMatrix3");
}

template <FloatingPoint T>
Matrix4<T> ToRotationMatrix4(const Quaternion<T>& rotation)
{
    const Vector3<T> translation = Vector3<T>::Zero();
    const Vector3<T> scale = Vector3<T>::Ones();
    return ComposeTRS(translation, rotation, scale);
}

template <FloatingPoint T>
Vector3<T> RotateVector(const Quaternion<T>& rotation, const Vector3<T>& vector)
{
    if (!Transform3DDetail::IsUnit(rotation) || !vector.allFinite())
    {
        throw std::system_error(std::make_error_code(std::errc::invalid_argument), "RotateVector");
    }
    return Transform3DDetail::Require(
        Transform3DDetail::Finite(Vector3<T>(rotation * vector)), "RotateVector");
}

template <FloatingPoint T>
Matrix4<T> TranslationMatrix(const Vector3<T>& translation)
{
    const Quaternion<T> rotation = Quaternion<T>::Identity();
    const Vector3<T> scale = Vector3<T>::Ones();
    return ComposeTRS(translation, rotation, scale);
}

template <FloatingPoint T>
Matrix4<T> ScaleMatrix(const Vector3<T>& scale)
{
    const Vector3<T> translation = Vector3<T>::Zero();
    const Quaternion<T> rotation = Quaternion<T>::Identity();
    return ComposeTRS(translation, rotation, scale);
}

template <FloatingPoint T>
Matrix4<T> ComposeTRS(
    const Vector3<T>& translation, const Quaternion<T>& rotation, const Vector3<T>& scale)
{
    return Transform3DDetail::Require(
        Transform3DDetail::TRS(translation, rotation, scale), "ComposeTRS");
}

template <FloatingPoint T>
Vector3<T> TransformPoint(const Matrix4<T>& transform, const Vector3<T>& point)
{
    return Transform3DDetail::Require(
        Transform3DDetail::AffineVector(transform, point, true), "TransformPoint");
}

template <FloatingPoint T>
Vector3<T> TransformDirection(const Matrix4<T>& transform, const Vector3<T>& direction)
{
    return Transform3DDetail::Require(
        Transform3DDetail::AffineVector(transform, direction, false), "TransformDirection");
}

template <FloatingPoint T>
Matrix3<T> NormalMatrix(const Matrix4<T>& transform)
{
    return Transform3DDetail::Require(TryNormalMatrix(transform), "NormalMatrix");
}

template <FloatingPoint T>
Result<Matrix3<T>> TryNormalMatrix(const Matrix4<T>& transform)
{
    return Transform3DDetail::Normal(transform);
}

template <FloatingPoint T>
Vector3<T> TransformNormal(const Matrix4<T>& transform, const Vector3<T>& normal)
{
    if (!normal.allFinite())
    {
        throw std::system_error(
            std::make_error_code(std::errc::invalid_argument), "TransformNormal");
    }
    return Transform3DDetail::Require(
        Transform3DDetail::Finite(Vector3<T>(NormalMatrix(transform) * normal)), "TransformNormal");
}

template <FloatingPoint T>
Normal3<T> TransformNormal(const Matrix4<T>& transform, const Normal3<T>& normal)
{
    return Normal3<T>{TransformNormal(transform, normal.Coordinates())};
}

template <FloatingPoint T>
Matrix4<T> LookAtRH(const Vector3<T>& eye, const Vector3<T>& target, const Vector3<T>& up)
{
    return Transform3DDetail::Require(
        Transform3DDetail::View(eye, target, up, Transform3DDetail::Handedness::Right), "LookAtRH");
}

template <FloatingPoint T>
Matrix4<T> LookAtLH(const Vector3<T>& eye, const Vector3<T>& target, const Vector3<T>& up)
{
    return Transform3DDetail::Require(
        Transform3DDetail::View(eye, target, up, Transform3DDetail::Handedness::Left), "LookAtLH");
}

template <FloatingPoint T>
Matrix4<T> PerspectiveRH(T fovY, T aspect, T zNear, T zFar, ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::Perspective(
            fovY, aspect, zNear, zFar, depth, Transform3DDetail::Handedness::Right),
        "PerspectiveRH");
}

template <FloatingPoint T>
Matrix4<T> PerspectiveLH(T fovY, T aspect, T zNear, T zFar, ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::Perspective(
            fovY, aspect, zNear, zFar, depth, Transform3DDetail::Handedness::Left),
        "PerspectiveLH");
}

template <FloatingPoint T>
Matrix4<T> FrustumRH(T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::BoxProjection(
            left, right, bottom, top, zNear, zFar, depth, true,
            Transform3DDetail::Handedness::Right),
        "FrustumRH");
}

template <FloatingPoint T>
Matrix4<T> FrustumLH(T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::BoxProjection(
            left, right, bottom, top, zNear, zFar, depth, true,
            Transform3DDetail::Handedness::Left),
        "FrustumLH");
}

template <FloatingPoint T>
Matrix4<T> OrthographicRH(T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::BoxProjection(
            left, right, bottom, top, zNear, zFar, depth, false,
            Transform3DDetail::Handedness::Right),
        "OrthographicRH");
}

template <FloatingPoint T>
Matrix4<T> OrthographicLH(T left, T right, T bottom, T top, T zNear, T zFar, ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::BoxProjection(
            left, right, bottom, top, zNear, zFar, depth, false,
            Transform3DDetail::Handedness::Left),
        "OrthographicLH");
}

template <FloatingPoint T>
Vector3<T> ProjectToNdc(const Matrix4<T>& worldToClip, const Vector3<T>& point)
{
    return Transform3DDetail::Require(TryProjectToNdc(worldToClip, point), "ProjectToNdc");
}

template <FloatingPoint T>
Vector3<T> UnprojectFromNdc(const Matrix4<T>& clipToWorld, const Vector3<T>& ndc)
{
    return Transform3DDetail::Require(TryUnprojectFromNdc(clipToWorld, ndc), "UnprojectFromNdc");
}

template <FloatingPoint T>
Result<Vector3<T>> TryProjectToNdc(const Matrix4<T>& worldToClip, const Vector3<T>& point)
{
    return Transform3DDetail::HomogeneousPoint(worldToClip, point);
}

template <FloatingPoint T>
Result<Vector3<T>> TryUnprojectFromNdc(const Matrix4<T>& clipToWorld, const Vector3<T>& ndc)
{
    return Transform3DDetail::HomogeneousPoint(clipToWorld, ndc);
}

template <FloatingPoint T>
Vector3<T> ProjectToViewport(
    const Matrix4<T>& worldToClip, const Vector3<T>& point, const Viewport<T>& viewport,
    ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::WindowPoint(worldToClip, point, viewport, depth, false),
        "ProjectToViewport");
}

template <FloatingPoint T>
Vector3<T> UnprojectFromViewport(
    const Matrix4<T>& clipToWorld, const Vector3<T>& point, const Viewport<T>& viewport,
    ClipDepth depth)
{
    return Transform3DDetail::Require(
        Transform3DDetail::WindowPoint(clipToWorld, point, viewport, depth, true),
        "UnprojectFromViewport");
}

} // namespace rad
