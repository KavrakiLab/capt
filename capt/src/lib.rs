//! # Collision-Affording Point Trees: SIMD-Amenable Nearest Neighbors for Fast Collision Checking
//!
//! This is a Rust implementation of the _collision-affording point tree_ (CAPT), a data structure
//! for SIMD-parallel collision-checking between spheres and point clouds.
//!
//! You may also want to look at the following other sources:
//!
//! - [The paper](https://arxiv.org/abs/2406.02807)
//! - [C++ implementation](https://github.com/KavrakiLab/vamp)
//! - [Blog post about it](https://www.claytonwramsey.com/blog/captree)
//! - [Demo video](https://youtu.be/BzDKdrU1VpM)
//!
//! If you use this in an academic work, please cite it as follows:
//!
//! ```bibtex
//! @InProceedings{capt,
//!   title = {Collision-Affording Point Trees: {SIMD}-Amenable Nearest Neighbors for Fast Collision Checking},
//!   author = {Ramsey, Clayton W. and Kingston, Zachary and Thomason, Wil and Kavraki, Lydia E.},
//!   booktitle = {Robotics: Science and Systems},
//!   date = {2024},
//!   url = {http://arxiv.org/abs/2406.02807},
//!   note = {To Appear.}
//! }
//! ```
//!
//! ## Usage
//!
//! The core data structure in this library is the [`Capt`], which is a search tree used for
//! collision checking. [`Capt`]s are polymorphic over dimension and data type. On construction,
//! they take in a list of points in a point cloud and a _radius range_: a tuple of the minimum and
//! maximum radius used for querying.
//!
//! ```rust
//! use capt::Capt;
//!
//! // list of points in cloud
//! let points = [[0.0, 1.1], [0.2, 3.1]];
//! let r_min = 0.05;
//! let r_max = 2.0;
//!
//! let capt = Capt::<2>::new(&points, (r_min, r_max), 1);
//! ```
//!
//! Once you have a `Capt`, you can use it for collision-checking against spheres.
//! Correct answers are only guaranteed if you collision-check against spheres with a radius inside
//! the radius range.
//!
//! ```rust
//! # use capt::Capt;
//! # let points = [[0.0, 1.1], [0.2, 3.1]];
//! # let capt = Capt::<2>::new(&points, (0.05, 2.0), 1);
//! let center = [0.0, 0.0]; // center of sphere
//! let radius0 = 1.0; // radius of sphere
//! assert!(!capt.collides(&center, radius0));
//!
//! let radius1 = 1.5;
//! assert!(capt.collides(&center, radius1));
//! ```
//!
//! ## Optional features
//!
//! This crate exposes one feature, `simd`, which enables a SIMD-parallel interface for querying
//! `Capt`s. The `simd` feature requires nightly Rust and therefore should be considered unstable.
//! This enables the function `Capt::collides_simd`, a parallel collision checker for batches of
//! search queries.
//!
//! ## License
//!
//! This work is licensed to you under the Apache 2.0 license.
#![cfg_attr(feature = "simd", feature(portable_simd))]
#![cfg_attr(not(test), no_std)]
#![warn(clippy::pedantic, clippy::cargo, clippy::nursery, missing_docs)]

extern crate alloc;
use aligned_vec::{ABox, AVec, RuntimeAlign};
use alloc::{boxed::Box, vec, vec::Vec};

use core::{
    alloc::Layout,
    array,
    cmp::max,
    fmt::Debug,
    mem::size_of,
    ops::{Add, Sub},
};

#[cfg(feature = "simd")]
use core::{
    ops::{AddAssign, Mul, SubAssign},
    simd::{
        Mask, Select, Simd, SimdElement,
        cmp::{SimdPartialEq, SimdPartialOrd},
        ptr::SimdConstPtr,
    },
};

/// A generic trait representing values which may be used as an "axis;" that is, elements of a
/// vector representing a point.
///
/// An array of `Axis` values is a point which can be stored in a [`Capt`].
/// Accordingly, this trait specifies nearly all the requirements for points that [`Capt`]s require.
/// The only exception is that [`Axis`] values really ought to be [`Ord`] instead of [`PartialOrd`];
/// however, due to the disaster that is IEE 754 floating point numbers, `f32` and `f64` are not
/// totally ordered. As a compromise, we relax the `Ord` requirement so that you can use floats in a
/// `Capt`.
///
/// # Examples
///
/// ```
/// #[derive(Clone, Copy, PartialOrd, PartialEq)]
/// enum HyperInt {
///     MinusInf,
///     Real(i32),
///     PlusInf,
/// }
///
/// impl std::ops::Add for HyperInt {
/// // ...
/// #    type Output = Self;
/// #
/// #    fn add(self, rhs: Self) -> Self {
/// #        match (self, rhs) {
/// #            (Self::MinusInf, Self::PlusInf) => Self::Real(0), // evil, but who cares?
/// #            (Self::MinusInf, _) | (_, Self::MinusInf) => Self::MinusInf,
/// #            (Self::PlusInf, _) | (_, Self::PlusInf) => Self::PlusInf,
/// #            (Self::Real(x), Self::Real(y)) => Self::Real(x + y),
/// #        }
/// #    }
/// }
///
///
/// impl std::ops::Sub for HyperInt {
/// // ...
/// #    type Output = Self;
/// #
/// #    fn sub(self, rhs: Self) -> Self {
/// #        match (self, rhs) {
/// #            (Self::MinusInf, Self::MinusInf) | (Self::PlusInf, Self::PlusInf) => Self::Real(0), // evil, but who cares?
/// #            (Self::MinusInf, _) | (_, Self::PlusInf) => Self::MinusInf,
/// #            (Self::PlusInf, _) | (_, Self::MinusInf) => Self::PlusInf,
/// #            (Self::Real(x), Self::Real(y)) => Self::Real(x - y),
/// #        }
/// #    }
/// }
///
/// impl capt::Axis for HyperInt {
///     const ZERO: Self = Self::Real(0);
///     const INFINITY: Self = Self::PlusInf;
///     const NEG_INFINITY: Self = Self::MinusInf;
///
///     fn is_finite(self) -> bool {
///         matches!(self, Self::Real(_))
///     }
///
///     fn in_between(self, rhs: Self) -> Self {
///         match (self, rhs) {
///             (Self::PlusInf, Self::MinusInf) | (Self::MinusInf, Self::PlusInf) => Self::Real(0),
///             (Self::MinusInf, _) | (_, Self::MinusInf) => Self::MinusInf,
///             (Self::PlusInf, _) | (_, Self::PlusInf) => Self::PlusInf,
///             (Self::Real(a), Self::Real(b)) => Self::Real((a + b) / 2)
///         }
///     }
///
///     fn square(self) -> Self {
///         match self {
///             Self::PlusInf | Self::MinusInf => Self::PlusInf,
///             Self::Real(a) => Self::Real(a * a),
///         }
///     }
/// }
/// ```
pub trait Axis: PartialOrd + Copy + Sub<Output = Self> + Add<Output = Self> {
    /// A zero value.
    const ZERO: Self;
    /// A value which is larger than any finite value.
    const INFINITY: Self;
    /// A value which is smaller than any finite value.
    const NEG_INFINITY: Self;

    #[must_use]
    /// Determine whether this value is finite or infinite.
    fn is_finite(self) -> bool;

    #[must_use]
    /// Compute a value of `Self` which is halfway between `self` and `rhs`.
    /// If there are no legal values between `self` and `rhs`, it is acceptable to return `self`
    /// instead.
    fn in_between(self, rhs: Self) -> Self;

    #[must_use]
    /// Compute the square of this value.
    fn square(self) -> Self;
}

#[cfg(feature = "simd")]
/// A trait used for SIMD elements.
pub trait AxisSimdElement: SimdElement + Default + Axis {}

#[cfg(feature = "simd")]
/// A trait used for masks over SIMD vectors, used for parallel querying on [`Capt`]s.
///
/// The interface for this trait should be considered unstable since the standard SIMD API may
/// change with Rust versions.
pub trait AxisSimd<const L: usize>:
    Sized
    + SimdPartialOrd
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
where
    <Self as SimdPartialEq>::Mask: Copy,
{
    /// Cast a mask for a SIMD vector into a mask of `isize`s.
    fn cast_mask(mask: <Self as SimdPartialEq>::Mask) -> Mask<isize, L>;
    /// Determine whether a mask contains any true elements.
    fn mask_any(mask: <Self as SimdPartialEq>::Mask) -> bool;
    /// Lane-wise maximum of `self` and `other`.
    #[must_use]
    fn simd_max(self, other: Self) -> Self;
    /// Lane-wise select: `mask`'s true lanes take from `true_values`, false lanes from
    /// `false_values`.
    #[must_use]
    fn select_native(
        mask: <Self as SimdPartialEq>::Mask,
        true_values: Self,
        false_values: Self,
    ) -> Self;
}

/// An index type used for lookups into and out of arrays.
///
/// This is implemented so that [`Capt`]s can use smaller index sizes (such as [`u32`] or [`u16`])
/// for improved memory performance.
pub trait Index: TryFrom<usize> + TryInto<usize> + Copy {
    /// The zero index. This must be equal to `(0usize).try_into().unwrap()`.
    const ZERO: Self;
}

#[cfg(feature = "simd")]
/// A SIMD parallel version of [`Index`].
///
/// This is used for implementing SIMD lookups in a [`Capt`].
/// The interface for this trait should be considered unstable since the standard SIMD API may
/// change with Rust versions.
pub trait IndexSimd: SimdElement + Default {
    #[must_use]
    /// Convert a SIMD array of `Self` to a SIMD array of `usize`, without checking that each
    /// element is valid.
    ///
    /// # Safety
    ///
    /// This function is only safe if all values of `x` are valid when converted to a `usize`.
    unsafe fn to_simd_usize_unchecked<const L: usize>(x: Simd<Self, L>) -> Simd<usize, L>;
}

macro_rules! impl_axis {
    ($t: ty, $tm: ty) => {
        impl Axis for $t {
            const ZERO: Self = 0.0;
            const INFINITY: Self = <$t>::INFINITY;
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }

            fn in_between(self, rhs: Self) -> Self {
                (self + rhs) / 2.0
            }

            fn square(self) -> Self {
                self * self
            }
        }

        #[cfg(feature = "simd")]
        impl AxisSimdElement for $t {}

        #[cfg(feature = "simd")]
        impl<const L: usize> AxisSimd<L> for Simd<$t, L> {
            fn cast_mask(mask: <Self as SimdPartialEq>::Mask) -> Mask<isize, L> {
                mask.into()
            }
            fn mask_any(mask: <Self as SimdPartialEq>::Mask) -> bool {
                mask.any()
            }
            fn simd_max(self, other: Self) -> Self {
                <Self as core::simd::num::SimdFloat>::simd_max(self, other)
            }
            fn select_native(
                mask: <Self as SimdPartialEq>::Mask,
                true_values: Self,
                false_values: Self,
            ) -> Self {
                mask.select(true_values, false_values)
            }
        }
    };
}

macro_rules! impl_idx {
    ($t: ty) => {
        impl Index for $t {
            const ZERO: Self = 0;
        }

        #[cfg(feature = "simd")]
        impl IndexSimd for $t {
            unsafe fn to_simd_usize_unchecked<const L: usize>(x: Simd<Self, L>) -> Simd<usize, L> {
                unsafe { x.to_array().map(|a| a.try_into().unwrap_unchecked()).into() }
            }
        }
    };
}

impl_axis!(f32, i32);
impl_axis!(f64, i64);

impl_idx!(u8);
impl_idx!(u16);
impl_idx!(u32);
impl_idx!(u64);
impl_idx!(usize);

/// Number of affordance points [`Capt::scan_afforded`] processes per auto-vectorized block. Matches
/// the width of a 256-bit SIMD register for `f32` (e.g. AVX2).
const MIN_SCAN_LANES: usize = 8;

/// Clamp a floating-point number.
fn clamp<A: PartialOrd>(x: A, min: A, max: A) -> A {
    if x < min {
        min
    } else if x > max {
        max
    } else {
        x
    }
}

#[inline]
#[allow(clippy::cast_possible_wrap)]
#[cfg(feature = "simd")]
fn forward_pass_simd<A, const K: usize, const L: usize>(
    tests: &[A],
    centers: &[Simd<A, L>; K],
) -> Simd<isize, L>
where
    Simd<A, L>: AxisSimd<L>,
    A: AxisSimdElement,
    <Simd<A, L> as SimdPartialEq>::Mask: Copy,
{
    let n_levels = tests.len().trailing_ones();
    if n_levels == 0 {
        // A single-cell tree has every query land in cell 0.
        return Simd::splat(0);
    }

    // save a gather by unrolling the first iteration
    let one = Simd::splat(1);
    let root = Simd::splat(tests[0]);
    let cmp0 = centers[0].simd_ge(root);
    let cmp: Mask<isize, L> = Simd::<A, L>::cast_mask(cmp0);
    // `2 * 0 + 1 + bit` == `1 + bit`.
    let mut test_idxs: Simd<isize, L> = one + (cmp.to_simd() & one);
    let mut k = 1 % K;

    if n_levels >= 2 {
        // Unroll the second iteration too: at this point `test_idxs` is either 1 or 2, so the
        // next test value is one of exactly two options (`tests[1]` or `tests[2]`).
        let relevant_tests =
            Simd::<A, L>::select_native(cmp0, Simd::splat(tests[2]), Simd::splat(tests[1]));
        let cmp_results: Mask<isize, L> =
            Simd::<A, L>::cast_mask(centers[k].simd_ge(relevant_tests));
        test_idxs = (test_idxs << one) + one + (cmp_results.to_simd() & one);
        k = (k + 1) % K;
    }

    for _ in 2..n_levels {
        let test_ptrs = Simd::splat(tests.as_ptr()).wrapping_offset(test_idxs);
        let relevant_tests: Simd<A, L> = unsafe { Simd::gather_ptr(test_ptrs) };
        let cmp_results: Mask<isize, L> =
            Simd::<A, L>::cast_mask(centers[k].simd_ge(relevant_tests));

        test_idxs = (test_idxs << one) + one + (cmp_results.to_simd() & one);
        k = (k + 1) % K;
    }

    test_idxs - Simd::splat(tests.len() as isize)
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::module_name_repetitions)]
/// A collision-affording point tree (CAPT), which allows for efficient collision-checking in a
/// SIMD-parallel manner between spheres and point clouds.
///
/// # Generic parameters
///
/// - `K`: The dimension of the space.
/// - `A`: The value of the axes of each point. This should typically be `f32` or `f64`. This should
///   implement [`Axis`].
/// - `I`: The index integer. This should generally be an unsigned integer, such as `usize` or
///   `u32`. This should implement [`Index`].
///
/// # Examples
///
/// ```
/// // list of points in cloud
/// let points = [[0.0, 0.1], [0.4, -0.2], [-0.2, -0.1]];
///
/// // query radii must be between 0.0 and 0.2
/// let t = capt::Capt::<2>::new(&points, (0.0, 0.2), 1);
///
/// assert!(!t.collides(&[0.0, 0.3], 0.1));
/// assert!(t.collides(&[0.0, 0.2], 0.15));
/// ```
pub struct Capt<const K: usize, A = f32, I = usize> {
    /// The test values for determining which part of the tree to enter.
    ///
    /// The first element of `tests` should be the first value to test against.
    /// If we are less than `tests[0]`, we move on to `tests[1]`; if not, we move on to `tests[2]`.
    /// At the `i`-th test performed in sequence of the traversal, if we are less than
    /// `tests[idx]`, we advance to `2 * idx + 1`; otherwise, we go to `2 * idx + 2`.
    ///
    /// The length of `tests` must be `N`, rounded up to the next power of 2, minus one.
    tests: Box<[A]>,
    /// Axis-aligned bounding boxes containing the set of afforded points for each cell.
    aabbs: Box<[Aabb<A, K>]>,
    /// Indexes for the starts of the affordance buffer subsequence of `points` corresponding to
    /// each leaf cell in the tree.
    /// This buffer is padded with one extra `usize` at the end with the maximum length of `points`
    /// for the sake of branchless computation.
    starts: Box<[I]>,
    /// The sets of afforded points for each cell.
    afforded: [ABox<[A], RuntimeAlign>; K],
    /// The bounding box of every (finite) point in the tree, used to reject queries that cannot
    /// possibly collide before paying for a tree traversal at all.
    aabb_top: Aabb<A, K>,
    r_point: A,
    /// Log-base-2 of the number of lanes in this tree.
    lanes_log2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
/// A prismatic bounding volume.
pub struct Aabb<A, const K: usize> {
    /// The lower bound on the volume.
    pub lo: [A; K],
    /// The upper bound on the volume.
    pub hi: [A; K],
}

#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
/// The errors which can occur when calling [`Capt::try_new`].
pub enum NewCaptError {
    /// There were too many points in the provided cloud to be represented without integer
    /// overflow.
    TooManyPoints,
    /// At least one of the points had a non-finite value.
    NonFinite,
    /// The CAPT was constructed with a non-power-of-two lane count.
    InvalidLaneCount,
}

/// An iterator over the points in a [`Capt`].
/// This structure can only be created by [`Capt::points`].
/// This iterator also skips non-finite points.
///
/// # Examples
///
/// ```
/// # use capt::{Capt, Points};
/// let capt = Capt::<1>::new(&[[0.0]], (0.0, f32::INFINITY), 1);
/// let _points: Points<1> = capt.points();
/// ```
pub struct Points<'a, const K: usize, A = f32, I = usize> {
    afforded: [&'a [A]; K],
    starts: &'a [I],
    i: usize,
}

impl<A, I, const K: usize> Capt<K, A, I>
where
    A: Axis,
    I: Index,
{
    /// Construct a new CAPT containing all the points in `points`.
    ///
    /// `r_range` is a `(minimum, maximum)` pair containing the lower and upper bound on the
    /// radius of the balls which will be queried against the tree.
    /// `n_lanes` is the number of SIMD lanes to be used by this tree, and may be 1 for
    /// single-element batch requests.
    ///
    /// # Panics
    ///
    /// This function will panic if there are too many points in the tree to be addressed by `I`, or
    /// if any points contain non-finite non-real value. This can even be the case if there are
    /// fewer points in `points` than can be addressed by `I` as the CAPT may duplicate points
    /// for efficiency.
    ///
    /// # Examples
    ///
    /// ```
    /// let points = [[0.0]];
    ///
    /// let capt = capt::Capt::<1>::new(&points, (0.0, f32::INFINITY), 1);
    ///
    /// assert!(capt.collides(&[1.0], 1.5));
    /// assert!(!capt.collides(&[1.0], 0.5));
    /// ```
    ///
    /// If there are too many points in `points`, this could cause a panic!
    ///
    /// ```rust,should_panic
    /// let points = [[0.0]; 256];
    ///
    /// // note that we are using `u8` as our index type
    /// let capt = capt::Capt::<1, f32, u8>::new(&points, (0.0, f32::INFINITY), 1);
    /// ```
    pub fn new(points: &[[A; K]], r_range: (A, A), n_lanes: usize) -> Self {
        Self::try_new(points, r_range, n_lanes)
            .expect("index type I must be able to support all points in CAPT during construction")
    }

    /// Construct a new CAPT containing all the points in `points` with a point radius `r_point`.
    ///
    /// `r_range` is a `(minimum, maximum)` pair containing the lower and upper bound on the
    /// radius of the balls which will be queried against the tree.
    /// These bounds do not include `r_point`.
    /// `n_lanes` is the number of SIMD lanes to be used by this tree, and may be 1 for
    /// single-element batch requests.
    ///
    /// # Panics
    ///
    /// This function will panic if there are too many points in the tree to be addressed by `I`, or
    /// if any points contain non-finite non-real value. This can even be the case if there are
    /// fewer points in `points` than can be addressed by `I` as the CAPT may duplicate points
    /// for efficiency.
    ///
    /// # Examples
    ///
    /// ```
    /// let points = [[0.0]];
    ///
    /// let capt = capt::Capt::<1>::with_point_radius(&points, (0.0, f32::INFINITY), 0.2, 1);
    ///
    /// assert!(capt.collides(&[1.0], 1.5));
    /// assert!(!capt.collides(&[1.0], 0.5));
    /// ```
    ///
    /// If there are too many points in `points`, this could cause a panic!
    ///
    /// ```rust,should_panic
    /// let points = [[0.0]; 256];
    ///
    /// // note that we are using `u8` as our index type
    /// let capt = capt::Capt::<1, f32, u8>::with_point_radius(&points, (0.0, f32::INFINITY), 0.2, 1);
    /// ```
    pub fn with_point_radius(
        points: &[[A; K]],
        r_range: (A, A),
        r_point: A,
        n_lanes: usize,
    ) -> Self {
        Self::try_with_point_radius(points, r_range, r_point, n_lanes)
            .expect("index type I must be able to support all points in CAPT during construction")
    }

    /// Construct a new CAPT containing all the points in `points`, checking for index overflow.
    ///
    /// `r_range` is a `(minimum, maximum)` pair containing the lower and upper bound on the
    /// radius of the balls which will be queried against the tree.
    /// `n_lanes` is the number of SIMD lanes to be used by this tree, and may be 1 for
    /// single-element batch requests.
    ///
    /// # Errors
    ///
    /// This function will return `Err(NewCaptError::TooManyPoints)` if there are too many points to
    /// be indexed by `I`. It will return `Err(NewCaptError::NonFinite)` if any element of
    /// `points` is non-finite.
    ///
    /// # Examples
    ///
    /// Unwrapping the output from this function is equivalent to calling [`Capt::new`].
    ///
    /// ```
    /// let points = [[0.0]];
    ///
    /// let capt = capt::Capt::<1>::try_new(&points, (0.0, f32::INFINITY), 1).unwrap();
    /// ```
    ///
    /// In failure, we get an `Err`.
    ///
    /// ```
    /// let points = [[0.0]; 256];
    ///
    /// // note that we are using `u8` as our index type
    /// let opt = capt::Capt::<1, f32, u8>::try_new(&points, (0.0, f32::INFINITY), 8);
    ///
    /// assert!(opt.is_err());
    /// ```
    pub fn try_new(
        points: &[[A; K]],
        r_range: (A, A),
        n_lanes: usize,
    ) -> Result<Self, NewCaptError> {
        Self::try_with_point_radius(points, r_range, A::ZERO, n_lanes)
    }

    /// Construct a new CAPT containing all the points in `points` with a point radius `r_point`,
    /// checking for index overflow.
    ///
    /// `r_range` is a `(minimum, maximum)` pair containing the lower and upper bound on the
    /// radius of the balls which will be queried against the tree.
    /// These bounds do not include `r_point`.
    /// `n_lanes` is the number of SIMD lanes to be used by this tree, and may be 1 for
    /// single-element batch requests.
    ///
    /// # Errors
    ///
    /// This function will return `Err(NewCaptError::TooManyPoints)` if there are too many points to
    /// be indexed by `I`. It will return `Err(NewCaptError::NonFinite)` if any element of
    /// `points` is non-finite.
    ///
    /// # Examples
    ///
    /// Unwrapping the output from this function is equivalent to calling
    /// [`Capt::with_point_radius`].
    ///
    /// ```
    /// let points = [[0.0]];
    ///
    /// let capt =
    ///     capt::Capt::<1>::try_with_point_radius(&points, (0.0, f32::INFINITY), 0.01, 1).unwrap();
    /// ```
    ///
    /// In failure, we get an `Err`.
    ///
    /// ```
    /// let points = [[0.0]; 256];
    ///
    /// // note that we are using `u8` as our index type
    /// let opt =
    ///     capt::Capt::<1, f32, u8>::try_with_point_radius(&points, (0.0, f32::INFINITY), 0.01, 1);
    ///
    /// assert!(opt.is_err());
    /// ```
    pub fn try_with_point_radius(
        points: &[[A; K]],
        r_range: (A, A),
        r_point: A,
        n_lanes: usize,
    ) -> Result<Self, NewCaptError> {
        let n2 = points.len().next_power_of_two();

        if !n_lanes.is_power_of_two() {
            return Err(NewCaptError::InvalidLaneCount);
        }
        let lanes_log2 = n_lanes.ilog2();

        if points.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
            return Err(NewCaptError::NonFinite);
        }

        // Queries look for points within `radius + r_point` of their center, so the affordance
        // buffers have to be built for those distances rather than for the query radii alone.
        let r_range = (r_range.0 + r_point, r_range.1 + r_point);

        let mut tests = vec![A::INFINITY; n2 - 1].into_boxed_slice();

        // hack: just pad with infinity to make it a power of 2
        let mut points2 = vec![[A::INFINITY; K]; n2].into_boxed_slice();
        points2[..points.len()].copy_from_slice(points);

        let layout = Layout::array::<A>(n_lanes).map_err(|_| NewCaptError::InvalidLaneCount)?;
        let alignment = max(layout.size(), layout.align());
        // hack - reduce number of reallocations by allocating a lot of points from the start
        let mut afforded = array::from_fn(|_| AVec::with_capacity(alignment, n2 * 100));
        let mut starts = vec![I::ZERO; n2 + 1].into_boxed_slice();

        let mut aabbs = vec![
            Aabb {
                lo: [A::NEG_INFINITY; K],
                hi: [A::INFINITY; K],
            };
            n2
        ]
        .into_boxed_slice();

        let mut aabb_top = Aabb {
            lo: [A::INFINITY; K],
            hi: [A::NEG_INFINITY; K],
        };
        for p in points {
            aabb_top.insert(p);
        }

        unsafe {
            // SAFETY: We tested that `points` contains no `NaN` values.
            Self::new_help(
                &mut points2,
                &mut tests,
                &mut aabbs,
                &mut afforded,
                &mut starts,
                0,
                0,
                r_range,
                lanes_log2,
                Vec::new(),
                Aabb::ALL,
            )?;
        }

        Ok(Self {
            tests,
            starts,
            afforded: afforded.map(AVec::into_boxed_slice),
            aabbs,
            aabb_top,
            r_point,
            lanes_log2,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    /// # Safety
    ///
    /// This function will contain undefined behavior if `points` contains any `NaN` values.
    unsafe fn new_help(
        points: &mut [[A; K]],
        tests: &mut [A],
        aabbs: &mut [Aabb<A, K>],
        afforded: &mut [AVec<A, RuntimeAlign>; K],
        starts: &mut [I],
        k: usize,
        i: usize,
        r_range: (A, A),
        lanes_log2: u32,
        mut in_range: Vec<[A; K]>,
        cell: Aabb<A, K>,
    ) -> Result<(), NewCaptError> {
        // Every cell's affordance buffer is padded out to a multiple of `lanes_mask + 1`
        // elements, matching the tree's requested `n_lanes`.
        //
        // It's tempting to always pad to at least `MIN_SCAN_LANES`, regardless of `n_lanes`, so
        // that `Capt::collides`'s auto-vectorized scan always has a full block to work with, even
        // for a `Capt` constructed with `n_lanes == 1`. Real point clouds make this a bad trade:
        // most cells in a well-built CAPT hold only their single representative point.
        let lanes_mask = (1usize << lanes_log2) - 1;
        unsafe {
            let rsq_min = r_range.0.square();
            if let [rep] = *points {
                let z = i - tests.len();
                let aabb = &mut aabbs[z];
                *aabb = Aabb { lo: rep, hi: rep };
                if rep[0].is_finite() {
                    // lanes for afforded points
                    for k in 0..K {
                        afforded[k].push(rep[k]);
                    }
                    let mut n_points_added = 1;

                    // populate affordance buffer if the representative doesn't cover everything
                    if !cell.contained_by_ball(&rep, rsq_min) {
                        for ak in afforded.iter_mut() {
                            ak.reserve(ak.len() + in_range.len());
                        }
                        for p in in_range {
                            aabb.insert(&p);

                            // add this point to the lane
                            for k in 0..K {
                                afforded[k].push(p[k]);
                            }
                            n_points_added += 1;
                        }
                    }
                    // fill out the last block with infinities
                    while n_points_added & lanes_mask != 0 {
                        for aff in afforded.iter_mut() {
                            aff.push(A::INFINITY);
                        }
                        n_points_added += 1;
                    }

                    assert_eq!(afforded[0].len() & lanes_mask, 0);
                    for k in 0..(K - 1) {
                        assert_eq!(afforded[k].len(), afforded[k + 1].len());
                    }
                }

                starts[z + 1] = afforded[0]
                    .len()
                    .try_into()
                    .map_err(|_| NewCaptError::TooManyPoints)?;
                let is_misaligned = (starts[z + 1])
                    .try_into()
                    .is_ok_and(|start| (start & lanes_mask) != 0);
                assert!(
                    !is_misaligned,
                    "start indices for affordance bufs must be aligned"
                );
                return Ok(());
            }

            let test = median_partition(points, k);
            tests[i] = test;

            let (lhs, rhs) = points.split_at_mut(points.len() / 2);
            let (lo_vol, hi_vol) = cell.split(test, k);

            let lo_too_small = distsq(lo_vol.lo, lo_vol.hi) <= rsq_min;
            let hi_too_small = distsq(hi_vol.lo, hi_vol.hi) <= rsq_min;

            // retain only points which might be in the affordance buffer for the split-out cells
            let (lo_afford, hi_afford) = match (lo_too_small, hi_too_small) {
                (false, false) => {
                    // A single pass over `in_range` builds `hi_afford` fresh, while compacting the
                    // points that belong in `lo_afford` into `in_range`'s own storage in place
                    // (`write <= read` always, so this never reads a slot after it's been
                    // overwritten). This needs only one new allocation instead of two: the
                    // straightforward version (`clone` + two `retain`s, or two freshly
                    // `Vec::with_capacity`-ed outputs) always allocates twice, once for each side,
                    // even though one side can always reuse `in_range` directly.
                    let mut hi_afford = Vec::with_capacity(in_range.len() + lhs.len());
                    let mut write = 0;
                    for read in 0..in_range.len() {
                        let pt = in_range[read];
                        if pt[k].is_finite() && test - r_range.1 <= pt[k] {
                            hi_afford.push(pt);
                        }
                        if pt[k] <= test + r_range.1 {
                            in_range[write] = pt;
                            write += 1;
                        }
                    }
                    in_range.truncate(write);
                    let mut lo_afford = in_range;
                    lo_afford.extend(rhs.iter().filter(|pt| pt[k] <= test + r_range.1));
                    hi_afford.extend(
                        lhs.iter()
                            .filter(|pt| pt[k].is_finite() && test - r_range.1 <= pt[k]),
                    );

                    (lo_afford, hi_afford)
                }
                (false, true) => {
                    let mut lo_afford = in_range;
                    lo_afford.retain(|pt| pt[k] <= test + r_range.1);
                    lo_afford.extend(rhs.iter().filter(|pt| pt[k] <= test + r_range.1));

                    (lo_afford, Vec::new())
                }
                (true, false) => {
                    let mut hi_afford = in_range;
                    hi_afford.retain(|pt| test - r_range.1 <= pt[k]);
                    hi_afford.extend(
                        lhs.iter()
                            .filter(|pt| pt[k].is_finite() && test - r_range.1 <= pt[k]),
                    );

                    (Vec::new(), hi_afford)
                }
                (true, true) => (Vec::new(), Vec::new()),
            };

            let next_k = (k + 1) % K;
            Self::new_help(
                lhs,
                tests,
                aabbs,
                afforded,
                starts,
                next_k,
                2 * i + 1,
                r_range,
                lanes_log2,
                lo_afford,
                lo_vol,
            )?;
            Self::new_help(
                rhs,
                tests,
                aabbs,
                afforded,
                starts,
                next_k,
                2 * i + 2,
                r_range,
                lanes_log2,
                hi_afford,
                hi_vol,
            )?;

            Ok(())
        }
    }

    #[must_use]
    /// Determine whether a point in this tree is within a distance of `radius` to `center`.
    ///
    /// Note that this function will accept query radii outside of the range `r_range` passed to the
    /// construction for this CAPT in [`Capt::new`] or [`Capt::try_new`]. However, if the query
    /// radius is outside this range, the tree may erroneously return `false` (that is, erroneously
    /// report non-collision).
    ///
    /// # Examples
    ///
    /// ```
    /// let points = [[0.0; 3], [1.0; 3], [0.1, 0.5, 1.0]];
    /// let capt = capt::Capt::<3>::new(&points, (0.0, 1.0), 1);
    ///
    /// assert!(capt.collides(&[1.1; 3], 0.2));
    /// assert!(!capt.collides(&[2.0; 3], 1.0));
    ///
    /// // no guarantees about what this is, since the radius is greater than the construction range
    /// println!(
    ///     "collision check result is {:?}",
    ///     capt.collides(&[100.0; 3], 100.0)
    /// );
    /// ```
    pub fn collides(&self, center: &[A; K], mut radius: A) -> bool {
        radius = radius + self.r_point;
        let rsq = radius.square();

        // Fast rejection against the bounding box of every point in the tree
        if self.aabb_top.closest_distsq_to(center) > rsq {
            return false;
        }

        // forward pass through the tree
        let mut test_idx = 0;
        let mut k = 0;
        for _ in 0..self.tests.len().trailing_ones() {
            test_idx = 2 * test_idx
                + 1
                + usize::from(unsafe { *self.tests.get_unchecked(test_idx) } <= center[k]);
            k = (k + 1) % K;
        }

        // retrieve affordance buffer location
        let i = test_idx - self.tests.len();

        let (start, end) = unsafe {
            // SAFETY: `i + 1 < self.starts.len()` always holds, since `i` indexes a leaf cell and
            // `starts` has one extra trailing element past the last leaf.
            // The conversions to `usize` cannot fail, since they succeeded during construction.
            (
                (*self.starts.get_unchecked(i))
                    .try_into()
                    .unwrap_unchecked(),
                (*self.starts.get_unchecked(i + 1))
                    .try_into()
                    .unwrap_unchecked(),
            )
        };

        // The per-leaf AABB early-out only earns its keep for cells big enough that rejecting
        // saves a real scan. For a single-block cell (the common case — usually one representative
        // point plus padding) `aabb.closest_distsq_to` just recomputes the same distance the
        // one scan block is about to compute anyway, so skip it and go straight to the scan.
        if end - start > MIN_SCAN_LANES {
            let aabb = unsafe { self.aabbs.get_unchecked(i) };
            if aabb.closest_distsq_to(center) > rsq {
                return false;
            }
        }

        // SAFETY: `start..end` is a valid range into every `self.afforded[k]`, since it was
        // produced from two adjacent entries of `self.starts`.
        unsafe { self.scan_afforded(start, end, center, rsq) }
    }

    #[inline]
    /// Scan the affordance buffer over the half-open range `start..end`, searching for any point
    /// within a squared distance of `rsq` from `center`.
    ///
    /// Unlike a naive per-point scan, this processes the affordance buffer in fixed-size blocks
    /// with no early exit inside a block, which lets the compiler auto-vectorize the distance
    /// computation (mirroring the hand-vectorized inner loop of the reference C++
    /// implementation) whenever a cell happens to have at least [`MIN_SCAN_LANES`] afforded
    /// points, while a scalar loop (unavoidably the common case, since most cells hold only their
    /// single representative point) handles the remaining tail.
    ///
    /// # Safety
    ///
    /// `start..end` must be a valid range of indices into `self.afforded[k]` for every `k < K`.
    unsafe fn scan_afforded(&self, start: usize, end: usize, center: &[A; K], rsq: A) -> bool {
        let ptrs: [*const A; K] = array::from_fn(|k| self.afforded[k].as_ptr());
        let mut idx = start;

        unsafe {
            while idx + MIN_SCAN_LANES <= end {
                let mut dists = [A::ZERO; MIN_SCAN_LANES];
                for (k, &base) in ptrs.iter().enumerate() {
                    let c = center[k];
                    let block = base.add(idx);
                    for (j, d) in dists.iter_mut().enumerate() {
                        *d = *d + (*block.add(j) - c).square();
                    }
                }
                if dists.iter().any(|&d| d <= rsq) {
                    return true;
                }
                idx += MIN_SCAN_LANES;
            }

            while idx < end {
                let mut d = A::ZERO;
                for (k, &base) in ptrs.iter().enumerate() {
                    d = d + (*base.add(idx) - center[k]).square();
                }
                if d <= rsq {
                    return true;
                }
                idx += 1;
            }
        }

        false
    }

    /// Get the number of supported SIMD query lanes in this `Capt`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use capt::Capt;
    /// let capt1 = Capt::<1>::new(&[[0.0]], (0.0, f32::INFINITY), 1);
    /// assert_eq!(capt1.n_lanes(), 1);
    ///
    /// let capt16 = Capt::<1>::new(&[[0.0]], (0.0, f32::INFINITY), 16);
    /// assert_eq!(capt16.n_lanes(), 16);
    /// ```
    pub const fn n_lanes(&self) -> usize {
        1 << (self.lanes_log2 as usize)
    }

    /// Get an iterator over the points in this `Capt`.
    /// The iterator skips non-finite points.
    /// It makes no guarantee of iteration order.
    ///
    ///
    /// ```
    /// # use capt::{Capt, Points};
    /// let capt = Capt::<2>::new(&[[0.0, 1.0]], (0.0, f32::INFINITY), 1);
    /// for point in capt.points() {
    ///     println!("{point:?}");
    /// }
    /// ```
    pub fn points(&self) -> Points<'_, K, A, I> {
        Points {
            afforded: self.afforded.each_ref().map(|x| &**x),
            starts: &self.starts,
            i: 0,
        }
    }

    #[must_use]
    #[doc(hidden)]
    /// Get the total memory used (stack + heap) by this structure, measured in bytes.
    /// This function should not be considered stable; it is only used internally for benchmarks.
    pub fn memory_used(&self) -> usize {
        size_of::<Self>()
            + K * self.afforded[0].len() * size_of::<A>()
            + self.starts.len() * size_of::<I>()
            + self.tests.len() * size_of::<I>()
            + self.aabbs.len() * size_of::<Aabb<A, K>>()
    }

    #[must_use]
    #[doc(hidden)]
    #[allow(clippy::cast_precision_loss)]
    /// Get the average number of affordances per point.
    /// This function should not be considered stable; it is only used internally for benchmarks.
    pub fn affordance_size(&self) -> f64 {
        self.afforded[0].len() as f64 / (self.tests.len() + 1) as f64
    }
}

#[allow(clippy::mismatching_type_param_order)]
#[cfg(feature = "simd")]
impl<A, I, const K: usize> Capt<K, A, I>
where
    I: IndexSimd,
    A: Mul<Output = A>,
{
    #[must_use]
    /// Determine whether any sphere in the list of provided spheres intersects a point in this
    /// tree.
    ///
    /// # Panics
    ///
    /// This function will panic if the `Capt` was not constructed with a large enough lane count
    /// for the query.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(portable_simd)]
    /// use std::simd::Simd;
    ///
    /// let points = [[1.0, 2.0], [1.1, 1.1]];
    ///
    /// let centers = [
    ///     Simd::from_array([1.0, 1.1, 1.2, 1.3]), // x-positions
    ///     Simd::from_array([1.0, 1.1, 1.2, 1.3]), // y-positions
    /// ];
    /// let radii = Simd::splat(0.05);
    ///
    /// let tree = capt::Capt::<2, f32, u32>::new(&points, (0.0, 0.1), 4);
    ///
    /// println!("{tree:?}");
    ///
    /// assert!(tree.collides_simd(&centers, radii));
    /// ```
    pub fn collides_simd<const L: usize>(
        &self,
        centers: &[Simd<A, L>; K],
        mut radii: Simd<A, L>,
    ) -> bool
    where
        Simd<A, L>: AxisSimd<L>,
        A: AxisSimdElement,
        <Simd<A, L> as SimdPartialEq>::Mask: Copy,
    {
        assert!(L.is_power_of_two(), "lane count must be power of two");
        assert!(
            1 << self.lanes_log2 >= L,
            "lane count of query must be lower than lane count of CAPT"
        );
        radii += Simd::splat(self.r_point);

        // Fast rejection against the bounding box of every point in the tree. This uses the
        // cheap per-axis interval-overlap test rather than the true point-to-box distance: the
        // accurate test was measured to be ~2-2.5% slower here.
        let mut top_inbounds = Mask::splat(true);
        for (k, center) in centers.iter().enumerate() {
            top_inbounds &= Simd::<A, L>::cast_mask(
                (Simd::splat(self.aabb_top.lo[k]) - radii).simd_le(*center),
            );
        }
        for (k, center) in centers.iter().enumerate() {
            top_inbounds &=
                Simd::<A, L>::cast_mask(Simd::splat(self.aabb_top.hi[k]).simd_ge(*center - radii));
        }
        if !top_inbounds.any() {
            return false;
        }

        let zs = forward_pass_simd(&self.tests, centers);

        // Per-leaf rejection against each lane's cell AABB, using the true squared
        // point-to-box distance. Unlike the whole-tree top check above, the tighter test is worth
        // it here. `Aabb` is `#[repr(C)] { lo: [A; K], hi: [A; K] }`, so `lo[k]`/`hi[k]`
        // sit at offsets `k` and `K + k` from the cell base.
        let base_ptrs = Simd::splat(self.aabbs.as_ptr())
            .wrapping_offset(zs)
            .cast::<A>();
        let rsq = radii * radii;
        let zero = Simd::splat(A::ZERO);
        let mut distsq = zero;
        unsafe {
            for (k, center) in centers.iter().enumerate() {
                let lo = Simd::gather_ptr(base_ptrs.wrapping_add(Simd::splat(k)));
                let hi = Simd::gather_ptr(base_ptrs.wrapping_add(Simd::splat(K + k)));
                let outside = (lo - *center).simd_max(*center - hi).simd_max(zero);
                distsq += outside * outside;
            }
        }
        let inbounds = Simd::<A, L>::cast_mask(distsq.simd_le(rsq));
        if !inbounds.any() {
            return false;
        }

        // retrieve start/end pointers for the affordance buffer
        let start_ptrs = Simd::splat(self.starts.as_ptr()).wrapping_offset(zs);
        let starts = unsafe { I::to_simd_usize_unchecked(Simd::gather_ptr(start_ptrs)) }.to_array();
        let ends = unsafe {
            I::to_simd_usize_unchecked(Simd::gather_ptr(start_ptrs.wrapping_add(Simd::splat(1))))
        }
        .to_array();

        starts
            .into_iter()
            .zip(ends)
            .zip(inbounds.to_array())
            .enumerate()
            .filter_map(|(j, r)| r.1.then_some((j, r.0)))
            .any(|(j, (start, end))| {
                let mut n_center = [Simd::splat(A::ZERO); K];
                for k in 0..K {
                    n_center[k] = Simd::splat(centers[k][j]);
                }
                let rs = Simd::splat(radii[j]);
                let rs_sq = rs * rs;
                (start..end).step_by(L).any(|i| {
                    let mut dists_sq = Simd::splat(A::ZERO);
                    #[allow(clippy::needless_range_loop)]
                    for k in 0..K {
                        let vals: Simd<A, L> = unsafe { *self.afforded[k].as_ptr().add(i).cast() };
                        let diff = vals - n_center[k];
                        dists_sq += diff * diff;
                    }
                    Simd::<A, L>::mask_any(dists_sq.simd_le(rs_sq))
                })
            })
    }
}

impl<const K: usize, A: Axis, I: Index> Iterator for Points<'_, K, A, I> {
    type Item = [A; K];

    fn next(&mut self) -> Option<Self::Item> {
        while self.i + 1 < self.starts.len() {
            let j = self.starts[self.i]
                .try_into()
                .map_err(|_| ())
                .expect("must be able to convert index into usize");
            let j2 = self.starts[self.i + 1]
                .try_into()
                .map_err(|_| ())
                .expect("must be able to convert index into usize");
            self.i += 1;

            if j == j2 {
                // zero points in the afforded set
                continue;
            }
            let ret = self.afforded.map(|a| a[j]);

            // skip non-finite points
            if ret.iter().all(|x| x.is_finite()) {
                return Some(ret);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = if self.i + 1 >= self.starts.len() {
            0
        } else {
            self.starts.len() - self.i - 1
        };
        (0, Some(n))
    }
}

fn distsq<A: Axis, const K: usize>(a: [A; K], b: [A; K]) -> A {
    let mut total = A::ZERO;
    for i in 0..K {
        total = total + (a[i] - b[i]).square();
    }
    total
}

impl<A, const K: usize> Aabb<A, K>
where
    A: Axis,
{
    const ALL: Self = Self {
        lo: [A::NEG_INFINITY; K],
        hi: [A::INFINITY; K],
    };

    /// Split this volume by a test plane with value `test` along `dim`.
    const fn split(mut self, test: A, dim: usize) -> (Self, Self) {
        let mut rhs = self;
        self.hi[dim] = test;
        rhs.lo[dim] = test;

        (self, rhs)
    }

    fn contained_by_ball(&self, center: &[A; K], rsq: A) -> bool {
        let mut dist = A::ZERO;

        #[allow(clippy::needless_range_loop)]
        for k in 0..K {
            let lo_diff = (self.lo[k] - center[k]).square();
            let hi_diff = (self.hi[k] - center[k]).square();

            dist = dist + if lo_diff < hi_diff { hi_diff } else { lo_diff };
        }

        dist <= rsq
    }

    #[doc(hidden)]
    pub fn closest_distsq_to(&self, pt: &[A; K]) -> A {
        let mut dist = A::ZERO;

        #[allow(clippy::needless_range_loop)]
        for d in 0..K {
            let clamped = clamp(pt[d], self.lo[d], self.hi[d]);
            dist = dist + (pt[d] - clamped).square();
        }

        dist
    }

    fn insert(&mut self, point: &[A; K]) {
        self.lo
            .iter_mut()
            .zip(&mut self.hi)
            .zip(point)
            .for_each(|((l, h), &x)| {
                if *l > x {
                    *l = x;
                }
                if x > *h {
                    *h = x;
                }
            });
    }
}

#[inline]
/// Calculate the "true" median (halfway between two midpoints) and partition `points` about said
/// median along axis `d`.
///
/// # Safety
///
/// This function will result in undefined behavior if `points` contains any `NaN` values.
unsafe fn median_partition<A: Axis, const K: usize>(points: &mut [[A; K]], k: usize) -> A {
    unsafe {
        let (lh, med_hi, _) = points.select_nth_unstable_by(points.len() / 2, |a, b| {
            a[k].partial_cmp(&b[k]).unwrap_unchecked()
        });
        let med_lo = lh
            .iter_mut()
            .map(|p| p[k])
            .max_by(|a, b| a.partial_cmp(b).unwrap_unchecked())
            .unwrap();
        A::in_between(med_lo, med_hi[k])
    }
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::SmallRng};

    use super::*;

    #[test]
    fn build_simple() {
        let points = [[0.0, 0.1], [0.4, -0.2], [-0.2, -0.1]];
        let t = Capt::<2>::new(&points, (0.0, 0.2), 1);
        println!("{t:?}");
    }

    #[test]
    fn exact_query_single() {
        let points = [[0.0, 0.1], [0.4, -0.2], [-0.2, -0.1]];
        let t = Capt::<2>::new(&points, (0.0, 0.2), 1);

        println!("{t:?}");

        let q0 = [0.0, -0.01];
        assert!(t.collides(&q0, 0.12));
    }

    #[test]
    fn another_one() {
        let points = [[0.0, 0.1], [0.4, -0.2], [-0.2, -0.1]];
        let t = Capt::<2>::new(&points, (0.0, 0.2), 1);

        println!("{t:?}");

        let q0 = [0.003_265_380_9, 0.106_527_805];
        assert!(t.collides(&q0, 0.02));
    }

    #[test]
    fn three_d() {
        let points = [
            [0.0; 3],
            [0.1, -1.1, 0.5],
            [-0.2, -0.3, 0.25],
            [0.1, -1.1, 0.5],
        ];

        let t = Capt::<3>::new(&points, (0.0, 0.2), 1);

        println!("{t:?}");
        assert!(t.collides(&[0.0, 0.1, 0.0], 0.11));
        assert!(!t.collides(&[0.0, 0.1, 0.0], 0.05));
    }

    #[test]
    fn fuzz() {
        const R: f32 = 0.04;
        let points = [[0.0, 0.1], [0.4, -0.2], [-0.2, -0.1]];
        let mut rng = SmallRng::seed_from_u64(1234);
        let t = Capt::<2>::new(&points, (0.0, R), 1);

        for _ in 0..10_000 {
            let p = [rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)];
            let collides = points.iter().any(|a| distsq(*a, p) <= R * R);
            println!("{p:?}; {collides}");
            assert_eq!(collides, t.collides(&p, R));
        }
    }

    #[cfg(feature = "simd")]
    #[test]
    fn fuzz_simd_dense() {
        use core::simd::Simd;

        const R: f32 = 0.25;
        const L: usize = 8;
        let mut rng = SmallRng::seed_from_u64(9001);
        // A moderately dense cloud so that leaf cells hold several afforded points and the
        // per-lane SIMD scan in `collides_simd` actually runs.
        let points: Vec<[f32; 3]> = (0..3000)
            .map(|_| {
                [
                    rng.random_range(-3.0..3.0),
                    rng.random_range(-3.0..3.0),
                    rng.random_range(-3.0..3.0),
                ]
            })
            .collect();
        let t = Capt::<3, f32, u32>::new(&points, (0.0, R), L);

        for _ in 0..3_000 {
            let centers: [Simd<f32, L>; 3] = array::from_fn(|_| {
                Simd::from_array(array::from_fn(|_| rng.random_range(-3.0..3.0)))
            });
            let radii = Simd::from_array(array::from_fn(|_| rng.random_range(0.0..R)));

            // ground truth: does any lane's sphere contain any point?
            let expected = (0..L).any(|l| {
                let q = [centers[0][l], centers[1][l], centers[2][l]];
                let r = radii[l];
                points.iter().any(|a| distsq(*a, q) <= r * r)
            });
            assert_eq!(expected, t.collides_simd(&centers, radii));
        }
    }

    #[test]
    fn fuzz_f64_dense() {
        const R: f64 = 0.3;
        let mut rng = SmallRng::seed_from_u64(42);
        let points: Vec<[f64; 3]> = (0..2000)
            .map(|_| {
                [
                    rng.random_range(-5.0..5.0),
                    rng.random_range(-5.0..5.0),
                    rng.random_range(-5.0..5.0),
                ]
            })
            .collect();
        let t = Capt::<3, f64, u32>::new(&points, (0.0, R), 1);

        for _ in 0..5_000 {
            let p = [
                rng.random_range(-5.0..5.0),
                rng.random_range(-5.0..5.0),
                rng.random_range(-5.0..5.0),
            ];
            let collides = points.iter().any(|a| distsq(*a, p) <= R * R);
            assert_eq!(collides, t.collides(&p, R), "query point {p:?}");
        }
    }

    #[test]
    /// This test _should_ fail, but it doesn't somehow?
    fn weird_bounds() {
        const R_SQ: f32 = 1.0;
        let points = [
            [-1.0, 0.0],
            [0.001, 0.0],
            [0.0, 0.5],
            [-1.0, 10.0],
            [-2.0, 10.0],
            [-3.0, 10.0],
            [-0.5, 0.0],
            [-11.0, 1.0],
            [-1.0, -0.5],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
            [4.0, 4.0],
            [5.0, 5.0],
            [6.0, 6.0],
            [7.0, 7.0],
        ];
        let rsq_range = (R_SQ - f32::EPSILON, R_SQ + f32::EPSILON);
        let t = Capt::<2>::new(&points, rsq_range, 1);
        println!("{t:?}");

        assert!(t.collides(&[-0.001, -0.2], 1.0));
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn does_it_partition() {
        let mut points = vec![[1.0], [2.0], [1.5], [2.1], [-0.5]];
        let median = unsafe { median_partition(&mut points, 0) };
        assert_eq!(median, 1.25);
        for p0 in &points[..points.len() / 2] {
            assert!(p0[0] <= median);
        }

        for p0 in &points[points.len() / 2..] {
            assert!(p0[0] >= median);
        }
    }

    #[test]
    fn point_radius() {
        let points = [[0.0, 0.0], [0.0, 1.0]];
        let r_range = (0.0, 1.0);

        let capt: Capt<_, _, u32> = Capt::with_point_radius(&points, r_range, 0.5, 8);
        assert!(capt.collides(&[0.6, 0.0], 0.2));
        assert!(!capt.collides(&[0.6, 0.0], 0.05));
    }

    #[test]
    fn point_radius_reaches_other_cell() {
        let points = [[0.0, 0.0], [1.0, 10.0]];
        let capt = Capt::<2>::with_point_radius(&points, (0.0, 0.1), 0.5, 1);

        // This center falls in the cell of the second point, but the first one is only 0.55 away.
        assert!(capt.collides(&[0.55, 0.0], 0.1));
    }

    #[test]
    fn fuzz_point_radius() {
        const R: f32 = 0.1;
        const R_POINT: f32 = 0.1;
        let mut rng = SmallRng::seed_from_u64(42);
        let points: Vec<[f32; 3]> = (0..1000)
            .map(|_| array::from_fn(|_| rng.random_range(-1.0..1.0)))
            .collect();
        let t = Capt::<3>::with_point_radius(&points, (0.0, R), R_POINT, 8);

        for _ in 0..5_000 {
            let p: [f32; 3] = array::from_fn(|_| rng.random_range(-1.0..1.0));
            let r = rng.random_range(0.0..R);
            let collides = points
                .iter()
                .any(|a| distsq(*a, p) <= (r + R_POINT).square());
            assert_eq!(collides, t.collides(&p, r), "center {p:?}, radius {r}");
            #[cfg(feature = "simd")]
            assert_eq!(
                collides,
                t.collides_simd(&p.map(Simd::<f32, 8>::splat), Simd::splat(r)),
                "center {p:?}, radius {r}"
            );
        }
    }

    #[test]
    fn get_points() {
        let mut points = [
            [-1.0, 0.0],
            [0.001, 0.0],
            [0.0, 0.5],
            [-1.0, 10.0],
            [-2.0, 10.0],
            [-3.0, 10.0],
            [-0.5, 0.0],
            [-11.0, 1.0],
            [-1.0, -0.5],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
            [4.0, 4.0],
            [5.0, 5.0],
            [6.0, 6.0],
            [7.0, 7.0],
            [9.0, 0.0],
        ];

        // sort points in order
        points.sort_by(|p1, p2| p1.partial_cmp(p2).unwrap());

        let capt = Capt::<2>::new(&points, (0.0, 0.1), 1);
        println!("{capt:?}");
        let mut points2 = capt.points().collect::<Vec<_>>();
        points2.sort_by(|p1, p2| p1.partial_cmp(p2).unwrap());

        assert_eq!(&points, &*points2);
    }
}
