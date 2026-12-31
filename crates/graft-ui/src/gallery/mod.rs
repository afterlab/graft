//! What a page of cards with pictures is made of, for the Model library and for Assets: nothing here knows of models.
//!
//! - [`pictures`]: a picture file at the size it is shown, read in the background; what was not looked at for a while is
//!   let go, so a page of any length holds the pictures on screen and a few more.
//! - [`grid`]: rows of cards in one scrolled list, only those in view built; the arrow keys go from card to card.
//! - [`stage`]: the one short film or sound that plays, drawn over its card, so the page is not built again for it.
//! - [`cover`]: the picture of a card with its mark, or with a play button and the waveform.
//! - [`shots`]: one to three pictures side by side at the top of a page.
//! - [`side`]: the list of places at the left.
//!
//! A page is opened as a tab of the window by [`crate::pages`].

pub mod cover;
pub mod grid;
pub mod pictures;
pub mod shots;
pub mod side;
pub mod stage;
