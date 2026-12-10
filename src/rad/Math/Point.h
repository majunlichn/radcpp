#pragma once

#include <rad/Math/Vector.h>

#include <concepts>
#include <utility>

namespace rad
{

template <typename T, int Size>
    requires std::is_trivially_copyable_v<T> && (Size > 0) &&
             (sizeof(VectorN<T, Size>) == static_cast<std::size_t>(Size) * sizeof(T))
class PointN
{
public:
    using Vector = rad::VectorN<T, Size>;

    PointN() = default;

    explicit PointN(Vector coordinates) : m_coord{std::move(coordinates)} {}

    template <typename... Components>
        requires (sizeof...(Components) == Size) &&
                 (std::convertible_to<Components, T> && ...)
    PointN(Components... components) : m_coord{static_cast<T>(components)...} {}

    [[nodiscard]] T& x()
        requires (Size >= 1)
    {
        return m_coord.x();
    }

    [[nodiscard]] const T& x() const
        requires (Size >= 1)
    {
        return m_coord.x();
    }

    [[nodiscard]] T& y()
        requires (Size >= 2)
    {
        return m_coord.y();
    }

    [[nodiscard]] const T& y() const
        requires (Size >= 2)
    {
        return m_coord.y();
    }

    [[nodiscard]] T& z()
        requires (Size >= 3)
    {
        return m_coord.z();
    }

    [[nodiscard]] const T& z() const
        requires (Size >= 3)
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

    [[nodiscard]] static PointN Zero()
    {
        return PointN{Vector::Zero()};
    }

private:
    Vector m_coord;
};

template <typename T>
using Point2 = PointN<T, 2>;

template <typename T>
using Point3 = PointN<T, 3>;

using Point2f = Point2<float>;
using Point2d = Point2<double>;
using Point2i = Point2<std::int32_t>;

using Point3f = Point3<float>;
using Point3d = Point3<double>;
using Point3i = Point3<std::int32_t>;

template <typename T, int Size>
[[nodiscard]] VectorN<T, Size> operator-(const PointN<T, Size>& lhs, const PointN<T, Size>& rhs)
{
    return lhs.Coordinates() - rhs.Coordinates();
}

template <typename T, int Size>
    requires FloatingPoint<T>
[[nodiscard]] T Distance(const PointN<T, Size>& p0, const PointN<T, Size>& p1)
{
    return Distance(p0.Coordinates(), p1.Coordinates());
}

template <typename T, int Size>
    requires FloatingPoint<T>
[[nodiscard]] T DistanceSquared(const PointN<T, Size>& p0, const PointN<T, Size>& p1)
{
    return DistanceSquared(p0.Coordinates(), p1.Coordinates());
}

template <typename T, int Size, ArithmeticVector Derived>
    requires std::same_as<typename Derived::Scalar, T> && VectorOfSize<Derived, Size>
[[nodiscard]] PointN<T, Size> operator+(
    const PointN<T, Size>& point, const Eigen::MatrixBase<Derived>& offset)
{
    return PointN<T, Size>{point.Coordinates() + offset};
}

template <typename T, int Size, ArithmeticVector Derived>
    requires std::same_as<typename Derived::Scalar, T> && VectorOfSize<Derived, Size>
[[nodiscard]] PointN<T, Size> operator+(
    const Eigen::MatrixBase<Derived>& offset, const PointN<T, Size>& point)
{
    return point + offset;
}

template <typename T, int Size, ArithmeticVector Derived>
    requires std::same_as<typename Derived::Scalar, T> && VectorOfSize<Derived, Size>
[[nodiscard]] PointN<T, Size> operator-(
    const PointN<T, Size>& point, const Eigen::MatrixBase<Derived>& offset)
{
    return PointN<T, Size>{point.Coordinates() - offset};
}

} // namespace rad
