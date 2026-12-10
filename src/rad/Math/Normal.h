#pragma once

#include <rad/Math/Vector.h>

#include <concepts>
#include <utility>

namespace rad
{

template <typename T>
    requires FloatingPoint<T>
class Normal3
{
public:
    using Vector = Vector3<T>;

    Normal3() = default;

    explicit Normal3(Vector coordinates) : m_coord{std::move(coordinates)} {}

    template <typename... Components>
        requires (sizeof...(Components) == 3) &&
                 (std::convertible_to<Components, T> && ...)
    Normal3(Components... components) : m_coord{static_cast<T>(components)...} {}

    [[nodiscard]] T& x()
    {
        return m_coord.x();
    }

    [[nodiscard]] const T& x() const
    {
        return m_coord.x();
    }

    [[nodiscard]] T& y()
    {
        return m_coord.y();
    }

    [[nodiscard]] const T& y() const
    {
        return m_coord.y();
    }

    [[nodiscard]] T& z()
    {
        return m_coord.z();
    }

    [[nodiscard]] const T& z() const
    {
        return m_coord.z();
    }

    [[nodiscard]] T& operator()(Eigen::Index index)
    {
        return m_coord(index);
    }

    [[nodiscard]] const T& operator()(Eigen::Index index) const
    {
        return m_coord(index);
    }

    [[nodiscard]] Vector& Coordinates()
    {
        return m_coord;
    }

    [[nodiscard]] const Vector& Coordinates() const
    {
        return m_coord;
    }

    [[nodiscard]] static Normal3 Zero()
    {
        return Normal3{Vector::Zero()};
    }

    [[nodiscard]] static Normal3 UnitX()
    {
        return Normal3{Vector::UnitX()};
    }

    [[nodiscard]] static Normal3 UnitY()
    {
        return Normal3{Vector::UnitY()};
    }

    [[nodiscard]] static Normal3 UnitZ()
    {
        return Normal3{Vector::UnitZ()};
    }

private:
    Vector m_coord;
};

using Normal3f = Normal3<float>;
using Normal3d = Normal3<double>;

template <FloatingPoint T>
[[nodiscard]] Normal3<T> operator-(const Normal3<T>& normal)
{
    return Normal3<T>{-normal.Coordinates()};
}

template <FloatingPoint T>
[[nodiscard]] Normal3<T> operator+(const Normal3<T>& lhs, const Normal3<T>& rhs)
{
    return Normal3<T>{lhs.Coordinates() + rhs.Coordinates()};
}

template <FloatingPoint T>
[[nodiscard]] Normal3<T> operator-(const Normal3<T>& lhs, const Normal3<T>& rhs)
{
    return Normal3<T>{lhs.Coordinates() - rhs.Coordinates()};
}

template <FloatingPoint T>
[[nodiscard]] Normal3<T> Normalize(const Normal3<T>& normal)
{
    return Normal3<T>{Normalize(normal.Coordinates())};
}

template <FloatingPoint T>
[[nodiscard]] Normal3<T> StableNormalize(const Normal3<T>& normal)
{
    return Normal3<T>{StableNormalize(normal.Coordinates())};
}

template <FloatingPoint T, FloatingPointVector Derived>
    requires VectorOfSize<Derived, 3> && std::same_as<typename Derived::Scalar, T>
[[nodiscard]] Normal3<T> FaceForward(
    const Normal3<T>& normal, const Eigen::MatrixBase<Derived>& direction)
{
    return Dot(normal, direction) < T{0} ? -normal : normal;
}

template <FloatingPoint T, FloatingPointVector Derived>
    requires VectorOfSize<Derived, 3> && std::same_as<typename Derived::Scalar, T>
[[nodiscard]] T Dot(const Normal3<T>& normal, const Eigen::MatrixBase<Derived>& vector)
{
    return Dot(normal.Coordinates(), vector);
}

template <FloatingPoint T, FloatingPointVector Derived>
    requires VectorOfSize<Derived, 3> && std::same_as<typename Derived::Scalar, T>
[[nodiscard]] T Dot(const Eigen::MatrixBase<Derived>& vector, const Normal3<T>& normal)
{
    return Dot(vector, normal.Coordinates());
}

} // namespace rad
