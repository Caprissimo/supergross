mod component;
mod one_component;
mod two_components;

pub(crate) use one_component::OneComponent;
pub(crate) use two_components::TwoComponents;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentId {
    First,
    Second,
}
