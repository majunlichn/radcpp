#pragma once

#include <rad/Math/Point.h>

#include <cassert>
#include <concepts>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

namespace rad
{

template <typename T, int Size>
    requires std::is_arithmetic_v<T> && (!std::same_as<T, bool>) &&
             (Size == 2 || Size == 3)
class AABBN
{
public:
    using Point = PointN<T, Size>;
    using Vector = VectorN<T, Size>;

    AABBN() : m_minCorner{Vector::Constant(std::numeric_limits<T>::max())},
              m_maxCorner{Vector::Constant(std::numeric_limits<T>::lowest())}
    {
    }

    explicit AABBN(Point point) : m_minCorner{std::move(point)}, m_maxCorner{m_minCorner} {}

    AABBN(Point first, Point second)
        : m_minCorner{Min(first.Coordinates(), second.Coordinates())},
          m_maxCorner{Max(first.Coordinates(), second.Coordinates())}
    {
    }

    template <typename U>
        requires std::constructible_from<T, U>
    explicit AABBN(const AABBN<U, Size>& other)
    {
        if (other.IsEmpty())
        {
            return;
        }

        m_minCorner = Point{other.MinCorner().Coordinates().template cast<T>()};
        m_maxCorner = Point{other.MaxCorner().Coordinates().template cast<T>()};
    }

    [[nodiscard]] const Point& MinCorner() const
    {
        return m_minCorner;
    }

    [[nodiscard]] Point& MinCorner()
    {
        return m_minCorner;
    }

    [[nodiscard]] const Point& MaxCorner() const
    {
        return m_maxCorner;
    }

    [[nodiscard]] Point& MaxCorner()
    {
        return m_maxCorner;
    }

    [[nodiscard]] const Point& operator[](Eigen::Index index) const
    {
        assert(index == 0 || index == 1);
        return index == 0 ? m_minCorner : m_maxCorner;
    }

    [[nodiscard]] Point& operator[](Eigen::Index index)
    {
        assert(index == 0 || index == 1);
        return index == 0 ? m_minCorner : m_maxCorner;
    }

    [[nodiscard]] Vector Diagonal() const
    {
        return m_maxCorner - m_minCorner;
    }

    [[nodiscard]] T Area() const
        requires (Size == 2)
    {
        const Vector diagonal = Diagonal();
        return diagonal.x() * diagonal.y();
    }

    [[nodiscard]] T SurfaceArea() const
        requires (Size == 3)
    {
        const Vector diagonal = Diagonal();
        return T{2} *
               (diagonal.x() * diagonal.y() + diagonal.x() * diagonal.z() +
                diagonal.y() * diagonal.z());
    }

    [[nodiscard]] T Volume() const
        requires (Size == 3)
    {
        return Diagonal().prod();
    }

    [[nodiscard]] Eigen::Index MaxExtentAxisIndex() const
    {
        const Vector diagonal = Diagonal();
        if constexpr (Size == 2)
        {
            return diagonal.x() > diagonal.y() ? 0 : 1;
        }
        else
        {
            if (diagonal.x() > diagonal.y() && diagonal.x() > diagonal.z())
            {
                return 0;
            }
            return diagonal.y() > diagonal.z() ? 1 : 2;
        }
    }

    [[nodiscard]] Point Corner(int corner) const
        requires (Size == 2)
    {
        assert(corner >= 0 && corner < 4);
        return Point{
            (*this)[(corner & 1)].x(),
            (*this)[(corner & 2) != 0].y(),
        };
    }

    [[nodiscard]] Point Corner(int corner) const
        requires (Size == 3)
    {
        assert(corner >= 0 && corner < 8);
        return Point{
            (*this)[(corner & 1)].x(),
            (*this)[(corner & 2) != 0].y(),
            (*this)[(corner & 4) != 0].z(),
        };
    }

    [[nodiscard]] Point Lerp(const Vector& amount) const
        requires FloatingPoint<T>
    {
        return Point{
            rad::Lerp(m_minCorner.Coordinates(), m_maxCorner.Coordinates(), amount)};
    }

    [[nodiscard]] Point Center() const
        requires FloatingPoint<T>
    {
        Point center;
        for (Eigen::Index i = 0; i < Size; ++i)
        {
            center(i) = std::midpoint(m_minCorner(i), m_maxCorner(i));
        }
        return center;
    }

    [[nodiscard]] Point ClosestPoint(const Point& point) const
    {
        return Point{
            Max(m_minCorner.Coordinates(), Min(m_maxCorner.Coordinates(), point.Coordinates()))};
    }

    [[nodiscard]] Vector NormalizedOffset(const Point& point) const
        requires FloatingPoint<T>
    {
        Vector offset = point - m_minCorner;
        const Vector diagonal = Diagonal();
        for (Eigen::Index i = 0; i < Size; ++i)
        {
            if (diagonal(i) > T{0})
            {
                offset(i) /= diagonal(i);
            }
        }
        return offset;
    }

    [[nodiscard]] bool IsEmpty() const
    {
        return (m_minCorner.Coordinates().array() >= m_maxCorner.Coordinates().array()).any();
    }

    [[nodiscard]] bool IsDegenerate() const
    {
        return (m_minCorner.Coordinates().array() > m_maxCorner.Coordinates().array()).any();
    }

    void BoundingSphere(Point& center, T& radius) const
        requires FloatingPoint<T>
    {
        center = Center();
        radius = Inside(center, *this) ? Distance(center, m_maxCorner) : T{0};
    }

    [[nodiscard]] bool operator==(const AABBN& other) const
    {
        return m_minCorner.Coordinates() == other.m_minCorner.Coordinates() &&
               m_maxCorner.Coordinates() == other.m_maxCorner.Coordinates();
    }

    [[nodiscard]] bool operator!=(const AABBN& other) const
    {
        return !(*this == other);
    }

private:
    Point m_minCorner{Vector::Constant(std::numeric_limits<T>::max())};
    Point m_maxCorner{Vector::Constant(std::numeric_limits<T>::lowest())};
};

template <typename T>
using AABB2 = AABBN<T, 2>;

template <typename T>
using AABB3 = AABBN<T, 3>;

using AABB2f = AABB2<float>;
using AABB2d = AABB2<double>;
using AABB2i = AABB2<std::int32_t>;

using AABB3f = AABB3<float>;
using AABB3d = AABB3<double>;
using AABB3i = AABB3<std::int32_t>;

template <typename T, int Size>
[[nodiscard]] AABBN<T, Size> Union(
    const AABBN<T, Size>& bounds, const PointN<T, Size>& point)
{
    AABBN<T, Size> result;
    result.MinCorner() = PointN<T, Size>{Min(bounds.MinCorner().Coordinates(),
                                             point.Coordinates())};
    result.MaxCorner() = PointN<T, Size>{Max(bounds.MaxCorner().Coordinates(),
                                             point.Coordinates())};
    return result;
}

template <typename T, int Size>
[[nodiscard]] AABBN<T, Size> Union(const AABBN<T, Size>& first, const AABBN<T, Size>& second)
{
    AABBN<T, Size> result;
    result.MinCorner() = PointN<T, Size>{
        Min(first.MinCorner().Coordinates(), second.MinCorner().Coordinates())};
    result.MaxCorner() = PointN<T, Size>{
        Max(first.MaxCorner().Coordinates(), second.MaxCorner().Coordinates())};
    return result;
}

template <typename T, int Size>
[[nodiscard]] AABBN<T, Size> Intersect(
    const AABBN<T, Size>& first, const AABBN<T, Size>& second)
{
    AABBN<T, Size> result;
    result.MinCorner() = PointN<T, Size>{
        Max(first.MinCorner().Coordinates(), second.MinCorner().Coordinates())};
    result.MaxCorner() = PointN<T, Size>{
        Min(first.MaxCorner().Coordinates(), second.MaxCorner().Coordinates())};
    return result;
}

template <typename T, int Size>
[[nodiscard]] bool Overlaps(const AABBN<T, Size>& first, const AABBN<T, Size>& second)
{
    return (first.MaxCorner().Coordinates().array() >=
            second.MinCorner().Coordinates().array()).all() &&
           (first.MinCorner().Coordinates().array() <=
            second.MaxCorner().Coordinates().array()).all();
}

template <typename T, int Size>
[[nodiscard]] bool Inside(const PointN<T, Size>& point, const AABBN<T, Size>& bounds)
{
    return (point.Coordinates().array() >= bounds.MinCorner().Coordinates().array()).all() &&
           (point.Coordinates().array() <= bounds.MaxCorner().Coordinates().array()).all();
}

template <typename T, int Size>
[[nodiscard]] bool Inside(const AABBN<T, Size>& inner, const AABBN<T, Size>& outer)
{
    return (inner.MinCorner().Coordinates().array() >=
            outer.MinCorner().Coordinates().array()).all() &&
           (inner.MaxCorner().Coordinates().array() <=
            outer.MaxCorner().Coordinates().array()).all();
}

template <typename T, int Size>
[[nodiscard]] bool InsideExclusive(const PointN<T, Size>& point, const AABBN<T, Size>& bounds)
{
    return (point.Coordinates().array() >= bounds.MinCorner().Coordinates().array()).all() &&
           (point.Coordinates().array() < bounds.MaxCorner().Coordinates().array()).all();
}

template <typename T, int Size, typename U>
    requires std::constructible_from<T, U>
[[nodiscard]] AABBN<T, Size> Expand(const AABBN<T, Size>& bounds, U delta)
{
    AABBN<T, Size> result;
    const VectorN<T, Size> offset = VectorN<T, Size>::Constant(static_cast<T>(delta));
    result.MinCorner() = bounds.MinCorner() - offset;
    result.MaxCorner() = bounds.MaxCorner() + offset;
    return result;
}

template <typename T, int Size>
    requires FloatingPoint<T>
[[nodiscard]] T DistanceSquared(const PointN<T, Size>& point, const AABBN<T, Size>& bounds)
{
    return rad::DistanceSquared(point, bounds.ClosestPoint(point));
}

template <typename T, int Size>
    requires FloatingPoint<T>
[[nodiscard]] T Distance(const PointN<T, Size>& point, const AABBN<T, Size>& bounds)
{
    return Sqrt(DistanceSquared(point, bounds));
}

} // namespace rad
