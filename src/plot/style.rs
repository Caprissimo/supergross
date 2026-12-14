use plotters::style::{BLACK, FontStyle, RGBColor, WHITE};

pub(super) const REFERENCE_PLOT_SIZE: f64 = 720.0;
pub(super) const FONT_FAMILY: &str = "CMU Serif, serif";
pub(super) const TICK_FONT_SIZE: f64 = 32.0;
pub(super) const TITLE_FONT_SIZE: f64 = 40.0;
pub(super) const SPATIAL_TITLE_STYLE: FontStyle = FontStyle::Italic;
pub(super) const DENSITY_TITLE_STYLE: FontStyle = FontStyle::Normal;
pub(super) const PHASE_TITLE_STYLE: FontStyle = FontStyle::Normal;
pub(super) const BACKGROUND_COLOR: RGBColor = WHITE;
pub(super) const AXIS_COLOR: RGBColor = BLACK;
pub(super) const AXIS_WIDTH: f64 = 1.0;
pub(super) const TICK_LENGTH: f64 = 4.0;
pub(super) const MARGIN_LEFT: f64 = 10.0;
pub(super) const MARGIN_TOP: f64 = 20.0;
pub(super) const X_LABEL_AREA: f64 = 80.0;
pub(super) const Y_LABEL_AREA: f64 = 90.0;
pub(super) const LABEL_PADDING: f64 = 60.0;
pub(super) const SPATIAL_TICK_FRACTIONS: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
pub(super) const SPATIAL_TICK_INSET: f64 = 0.9;
pub(super) const LABEL_SIGNIFICANT_DIGITS: usize = 3;
pub(super) const LABEL_FIXED_NOTATION_MIN: f64 = 0.01;
pub(super) const LABEL_FIXED_NOTATION_MAX: f64 = 1000.0;

pub(super) const CURVE_PLOT_HEIGHT: f64 = 540.0;
pub(super) const CURVE_LINE_COLOR: RGBColor = BLACK;
pub(super) const CURVE_LINE_WIDTH: f64 = 4.0;
pub(super) const CURVE_MARGIN_RIGHT: f64 = 20.0;
pub(super) const CURVE_DENSITY_Y_MAX_FACTOR: f64 = 1.1;
pub(super) const CURVE_PHASE_Y_MAX_FACTOR: f64 = 1.1;
pub(super) const CURVE_RECORD_AXIS_PADDING_FRACTION: f64 = 0.05;
pub(super) const CURVE_RECORD_CONSTANT_AXIS_MIN_SCALE: f64 = 1.0;
pub(super) const CURVE_RECORD_LAYOUT_SCALE: f64 = 1.0;
pub(super) const CURVE_TICK_FRACTIONS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

pub(super) const HEATMAP_COLORS: &[RGBColor] = &[
    RGBColor(255, 255, 255),
    RGBColor(128, 128, 128),
    RGBColor(0, 0, 0),
    RGBColor(66, 10, 104),
    RGBColor(147, 38, 103),
    RGBColor(221, 81, 58),
    RGBColor(250, 148, 7),
    RGBColor(249, 202, 53),
    RGBColor(252, 255, 164),
];
pub(super) const HEATMAP_PHASE_COLORS: &[RGBColor] = &[
    RGBColor(255, 255, 255),
    RGBColor(128, 128, 128),
    RGBColor(0, 0, 0),
    RGBColor(66, 10, 104),
    RGBColor(147, 38, 103),
    RGBColor(221, 81, 58),
    RGBColor(250, 148, 7),
    RGBColor(249, 202, 53),
    RGBColor(252, 255, 164),
    RGBColor(255, 255, 255),
];
pub(super) const HEATMAP_COLORBAR_SAMPLES: i32 = 255;
pub(super) const HEATMAP_COLORBAR_WIDTH: f64 = 48.0;
pub(super) const HEATMAP_COLORBAR_MARGIN_LEFT: f64 = 12.0;
pub(super) const HEATMAP_COLORBAR_MARGIN_RIGHT: f64 = 10.0;
pub(super) const HEATMAP_COLORBAR_LABEL_AREA: f64 = 110.0;
pub(super) const HEATMAP_COLORBAR_TICK_FRACTIONS: [f64; 4] =
    [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
pub(super) const HEATMAP_PHASE_COLORBAR_TICK_FRACTIONS: [f64; 5] =
    [0.0, 0.25, 0.5, 0.75, 1.0];
