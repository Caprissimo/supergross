use std::sync::OnceLock;

use plotters::style::{FontStyle, register_font};

use super::style;
use crate::error::{Result, SuperGrossError};

pub(super) fn register() -> Result<()> {
    static REGISTERED: OnceLock<std::result::Result<(), &'static str>> =
        OnceLock::new();

    REGISTERED
        .get_or_init(|| {
            register_font(
                style::FONT_FAMILY,
                FontStyle::Normal,
                include_bytes!("fonts/cmunrm.ttf"),
            )
            .map_err(|_| "invalid embedded Computer Modern regular font")?;
            register_font(
                style::FONT_FAMILY,
                FontStyle::Italic,
                include_bytes!("fonts/cmunti.ttf"),
            )
            .map_err(|_| "invalid embedded Computer Modern italic font")
        })
        .map_err(|reason| SuperGrossError::Plot(reason.into()))
}
