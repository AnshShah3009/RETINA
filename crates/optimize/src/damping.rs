//! The Levenberg-Marquardt damping schedule shared by the solvers.

/// Damping parameter with Nielsen's update rule: it falls smoothly with the
/// quality of the accepted steps and rises ever faster while steps are
/// rejected. Madsen, Nielsen and Tingleff (2004), algorithm 3.16.
pub(crate) struct Damping {
    pub lambda: f64,
    growth: f64,
}

impl Damping {
    /// Bounds on the diagonal that `lambda` scales, as in Ceres.
    const DIAGONAL: (f64, f64) = (1e-6, 1e32);

    pub fn new(lambda: f64) -> Self {
        Self {
            lambda,
            growth: 2.0,
        }
    }

    /// A diagonal entry with Marquardt damping.
    #[inline]
    pub fn apply(lambda: f64, diagonal: f64) -> f64 {
        diagonal + lambda * diagonal.clamp(Self::DIAGONAL.0, Self::DIAGONAL.1)
    }

    /// `gain` is the decrease of the cost over the decrease the model promised.
    pub fn accept(&mut self, gain: f64) {
        let factor = (1.0 - (2.0 * gain - 1.0).powi(3)).max(1.0 / 3.0);
        self.lambda = (self.lambda * factor).max(1e-15);
        self.growth = 2.0;
    }

    /// Returns `false` once the damping is so large that no step is left.
    pub fn reject(&mut self) -> bool {
        self.lambda *= self.growth;
        self.growth *= 2.0;
        self.lambda <= 1e16
    }
}
