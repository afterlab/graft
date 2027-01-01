//! Metrics (design px), radii, type roles, elevation, motion, zoom and layout breakpoints.

use crate::Rgba;
use std::time::Duration;

/// The interface text size; gpui-kit's Root sets the window rem from the theme font size, so this
/// is also the rem. The node canvas zooms by setting rem = `REM_PX * zoom` inside its element.
pub const REM_PX: f32 = 12.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Radius {
    /// Controls, chips, popup frames.
    Small,
    /// Node cards.
    Medium,
    /// Dialogs.
    Large,
    XLarge,
    /// Panels are square.
    Panel,
    Full,
}

pub fn radius(r: Radius) -> f32 {
    match r {
        Radius::Small => 3.0,
        Radius::Medium => 6.0,
        Radius::Large => 12.0,
        Radius::XLarge => 16.0,
        Radius::Panel => 0.0,
        Radius::Full => 9999.0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    Xxs,
    Xs,
    S,
    M,
    L,
    Xl,
    Xxl,
    Gutter,
    PanelHeader,
    ChromePadding,
    ChromeGap,
    ChromeGroupGap,
    ControlInset,
    MenuItemY,
    MenuItemX,
}

pub fn space(s: Space) -> f32 {
    use Space::*;
    match s {
        Xxs => 2.0,
        Xs => 4.0,
        S => 8.0,
        M => 12.0,
        L => 16.0,
        Xl => 24.0,
        Xxl => 32.0,
        Gutter => 6.0,
        PanelHeader => 10.0,
        ChromePadding => 3.0,
        ChromeGap => 4.0,
        ChromeGroupGap => 12.0,
        ControlInset => 1.0,
        MenuItemY => 6.0,
        MenuItemX => 10.0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Size {
    Control,
    ControlRoomy,
    ListRow,
    /// A row of a panel's list (sidebars, bottom panel).
    PanelRow,
    /// The status bar.
    StatusBar,
    /// A panel button of the status bar (its height; a little wider than tall).
    StatusButton,
    PropertyRow,
    TitleBar,
    /// The workflow tab row and the header of every panel region.
    TabBar,
    IconSmall,
    Icon,
    IconLarge,
    ScrollBarTrack,
    SliderTrack,
    SliderHandle,
    ProgressTrack,
    TooltipMaxWidth,
    MenuMinWidth,
    /// The shared list (dropdowns, completions): the tallest its rows get before they scroll, its widest, and a row
    /// with a picture.
    PickListMax,
    PickListMaxWidth,
    PickListPictureRow,
    PanelMinWidth,
    PropertiesLabelWidth,
    SetupProgressWidth,
    SetupDetailsMaxHeight,
    SettingsLabelWidth,
    ValueCellMin,
    NodeGrid,
    NodeCardWidth,
    NodeMinWidth,
    NodeTitleBand,
    NodeRow,
    NodePromptMinHeight,
    NodeChangedDot,
    NodeSocketDot,
    NodeSocketDotHover,
    NodeSocketHit,
    NodeRerouteDot,
    NodeLinkHit,
    NodeColumnGap,
    NodeRowGap,
    NodePreviewMax,
    /// Inline image preview under a file picker on a node.
    NodeImagePreview,
    /// The narrowest a node with a media slot may be resized to (the video transport fits).
    NodeMediaMinWidth,
    /// The smallest picture area a resized media node keeps.
    NodePreviewMin,
    /// The resize handle at a node's bottom-right corner and along its right edge (hit size).
    NodeResizeHandle,
    /// Height of the curve plot on a node.
    NodeCurveHeight,
    /// The colour swatch beside a colour field.
    NodeColorSwatch,
    /// The small caption line above a full-width control (prompt, curve).
    NodeCaption,
    /// A control point on a curve plot.
    NodeCurvePoint,
    ImageThumbnail,
    /// The narrowest thumbnail of the Outputs grid; the columns share the width that is left.
    OutputThumbMin,
    /// The shortest view of the selected output above the grid.
    OutputViewMin,
    /// The least height the search and one row of thumbnails keep when the divider is dragged down.
    OutputGridMin,
    /// A thumbnail of the strip under the full view of an output.
    OutputStrip,
    SelectionEdge,
    Hairline,
    WireWidth,
    WireWidthEmphasis,
    FocusRing,
    DragThreshold,
    SnapRadius,
    /// How near the edge of the canvas a drag pulls the view along (screen px).
    EdgePanZone,
    /// Controls inside a node row (slider, number, select trigger, seed, text).
    NodeControl,
    /// Empty media slot of a loader node (room for the pick-or-drop prompt).
    MediaSlotLoaderEmpty,
    /// Empty media slot of an output node.
    MediaSlotEmpty,
    /// Compare view width from which the mode row shows labels as well as icons.
    CompareRoomyWidth,
    /// Step arrows at both ends of a number field.
    NodeStepButton,
    /// Value cell beside a node slider.
    NodeSliderValue,
    ToggleTrackWidth,
    ToggleTrackHeight,
    ToggleKnob,
    /// Label column of a context-menu detail row.
    ContextLabelColumn,
    /// Widest category tail beside a palette result.
    PaletteTailMax,
    /// The node search list.
    PaletteWidth,
    /// The larger prompt editor.
    LargePromptWidth,
    LargePromptHeight,
    /// Level column of a log line.
    LogLevelColumn,
    /// Label column of the viewer metadata tables.
    ViewerLabelColumn,
    /// Tallest metadata block in the viewer before it scrolls.
    ViewerMetaMax,
    /// Widest text of a tooltip.
    ModelsInfoWidth,
    /// Width of the model details sheet.
    ModelsDetailWidth,
    /// Height of the model details sheet.
    ModelsDetailHeight,
    /// Hash column of a model row.
    ModelsHashColumn,
    /// A row of the model list (name and details).
    ModelsRow,
    /// The VRAM and RAM bars of the status bar.
    MemoryBarWidth,
    /// The resident-model card above the status bar.
    MemoryCardWidth,
    /// One chart of the resource card.
    MemoryChartHeight,
    /// The Plugins window.
    PluginsDialogWidth,
    /// Tallest plugin list in the Plugins window before it scrolls.
    PluginsListMax,
    /// The progress bar of the status bar.
    StatusProgressWidth,
    /// Height of the status-bar progress bar.
    StatusProgressHeight,
    /// The Queue shows its list and the details side by side from this width on.
    QueueWide,
    /// The Queue's list beside the details, until the divider is moved, and its least width.
    QueueListWidth,
    QueueListMin,
    /// What the Queue keeps of the list under the running job in a low panel (the column scrolls then).
    QueueLinesMin,
    /// Node column of the queue timeline (its most).
    QueueNodeColumn,
    /// Duration column of the queue timeline.
    QueueTimeColumn,
    /// The room a label of the timeline's ruler needs.
    QueueRulerLabel,
    /// One run in the list of a batch's runs, and the most that list takes of the details before it scrolls.
    QueueRunCell,
    QueueRunsMax,
    /// The widest the Assistant's messages and its box get; a wider panel centres them.
    ChatColumn,
    /// A line of work in the chat ("Added 3 nodes"): its whole row.
    ChatLine,
    /// Icons of the chat's lines and of the buttons under a message.
    ChatIcon,
    /// A button under a message.
    ChatAction,
    /// The Send and Stop button.
    ChatSend,
    /// The square on the Stop button.
    ChatStop,
    /// A picture in a message, and a result in the chat.
    ChatPicture,
    /// The height of the picture on an attachment's tile (its width: `ChatPicture`).
    ChatTile,
    /// The × on it.
    ChatTileClose,
    /// The longer side of the one picture of a sent message.
    ChatSent,
    /// The label column of a line's details.
    ChatDetailLabel,
    /// The tallest the list of nodes and results over the box gets.
    ChatListMax,
    /// The messages that wait over the box, before their list scrolls.
    ChatWaitingMax,
    /// The Right Sidebar's least width when it is first opened for the Assistant.
    ChatPanelWidth,
    /// From this width on the Assistant's list of chats stands beside the chat; a narrower panel opens it from the
    /// header, over the chat.
    ChatThreadsWide,
    /// The list of chats beside the chat, until its divider is moved; the least and the most it gets.
    ChatThreadsWidth,
    ChatThreadsMin,
    ChatThreadsMax,
    /// The model picker over the box: its width, and the tallest it gets before its list scrolls.
    ChatPicker,
    ChatPickerMax,
}

pub fn size(s: Size) -> f32 {
    use Size::*;
    match s {
        Control => 26.0,
        ControlRoomy => 32.0,
        ListRow => 32.0,
        PanelRow => 26.0,
        StatusBar => 28.0,
        StatusButton => 22.0,
        PropertyRow => 28.0,
        TitleBar => 34.0,
        TabBar => 32.0,
        IconSmall => 12.0,
        Icon => 16.0,
        IconLarge => 20.0,
        ScrollBarTrack => 12.0,
        SliderTrack => 4.0,
        SliderHandle => 12.0,
        ProgressTrack => 6.0,
        TooltipMaxWidth => 320.0,
        MenuMinWidth => 200.0,
        PickListMax => 468.0,
        PickListMaxWidth => 480.0,
        PickListPictureRow => 40.0,
        PanelMinWidth => 300.0,
        PropertiesLabelWidth => 96.0,
        SetupProgressWidth => 144.0,
        SetupDetailsMaxHeight => 240.0,
        SettingsLabelWidth => 150.0,
        ValueCellMin => 72.0,
        NodeGrid => 25.0,
        NodeCardWidth => 272.0,
        NodeMinWidth => 160.0,
        NodeTitleBand => 36.0,
        NodeRow => 26.0,
        NodePromptMinHeight => 72.0,
        NodeChangedDot => 5.0,
        NodeSocketDot => 12.0,
        NodeSocketDotHover => 14.0,
        NodeSocketHit => 16.0,
        NodeRerouteDot => 10.0,
        NodeLinkHit => 12.0,
        NodeColumnGap => 80.0,
        NodeRowGap => 24.0,
        NodePreviewMax => 320.0,
        NodeImagePreview => 96.0,
        NodeMediaMinWidth => 224.0,
        NodePreviewMin => 96.0,
        NodeResizeHandle => 16.0,
        NodeCurveHeight => 84.0,
        NodeColorSwatch => 14.0,
        NodeCaption => 22.0,
        NodeCurvePoint => 8.0,
        ImageThumbnail => 72.0,
        OutputThumbMin => 84.0,
        OutputViewMin => 180.0,
        OutputGridMin => 110.0,
        OutputStrip => 72.0,
        SelectionEdge => 2.0,
        Hairline => 1.0,
        WireWidth => 1.0,
        WireWidthEmphasis => 2.0,
        FocusRing => 1.5,
        DragThreshold => 4.0,
        SnapRadius => 24.0,
        EdgePanZone => 32.0,
        NodeControl => 22.0,
        MediaSlotLoaderEmpty => 66.0,
        MediaSlotEmpty => 44.0,
        CompareRoomyWidth => 450.0,
        NodeStepButton => 16.0,
        NodeSliderValue => 42.0,
        ToggleTrackWidth => 28.0,
        ToggleTrackHeight => 16.0,
        ToggleKnob => 12.0,
        ContextLabelColumn => 45.0,
        PaletteTailMax => 120.0,
        PaletteWidth => 380.0,
        LargePromptWidth => 920.0,
        LargePromptHeight => 420.0,
        LogLevelColumn => 43.2,
        ViewerLabelColumn => 153.6,
        ViewerMetaMax => 600.0,
        ModelsInfoWidth => 420.0,
        ModelsDetailWidth => 450.0,
        ModelsDetailHeight => 480.0,
        ModelsHashColumn => 57.6,
        ModelsRow => 51.2,
        MemoryBarWidth => 44.0,
        MemoryCardWidth => 380.0,
        MemoryChartHeight => 44.0,
        PluginsDialogWidth => 820.0,
        PluginsListMax => 480.0,
        StatusProgressWidth => 80.0,
        StatusProgressHeight => 3.0,
        QueueWide => 700.0,
        QueueListWidth => 380.0,
        QueueListMin => 260.0,
        QueueLinesMin => 96.0,
        QueueNodeColumn => 200.0,
        QueueTimeColumn => 100.0,
        QueueRulerLabel => 72.0,
        QueueRunCell => 64.0,
        QueueRunsMax => 112.0,
        ChatColumn => 680.0,
        ChatLine => 24.0,
        ChatIcon => 14.0,
        ChatAction => 24.0,
        ChatSend => 26.0,
        ChatStop => 10.0,
        ChatPicture => 96.0,
        ChatTile => 72.0,
        ChatTileClose => 18.0,
        ChatSent => 200.0,
        ChatDetailLabel => 84.0,
        ChatListMax => 240.0,
        ChatWaitingMax => 120.0,
        ChatPanelWidth => 360.0,
        ChatThreadsWide => 600.0,
        ChatThreadsWidth => 240.0,
        ChatThreadsMin => 180.0,
        ChatThreadsMax => 400.0,
        ChatPicker => 380.0,
        ChatPickerMax => 420.0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypeRole {
    /// Inter 12/500.
    Ui,
    /// Inter 10.5/500.
    UiSmall,
    /// Inter 10.5/600.
    UiSmallStrong,
    /// Geist Mono 11.5/500: every number, seed, hash and duration.
    Value,
    /// Inter 13/600.
    Title,
    /// Inter 14/600: a node card's title.
    NodeTitle,
    /// Inter 13/500: a node card's row labels.
    NodeLabel,
    /// Inter 13/400 on a 20 px line: text to read, the messages of the Assistant.
    Read,
    /// Inter 20/600: the name of a page (Preferences, the Model library).
    PageTitle,
    /// Inter 12/600: the name of a row in a card.
    RowTitle,
}

pub const FONT_UI: &str = "Inter";
pub const FONT_MONO: &str = "Geist Mono";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Font {
    pub family: &'static str,
    pub size: f32,
    pub weight: u16,
    pub line_height: f32,
}

pub fn font(role: TypeRole) -> Font {
    let (family, size, weight) = match role {
        TypeRole::Ui => (FONT_UI, 12.0, 500),
        TypeRole::UiSmall => (FONT_UI, 10.5, 500),
        TypeRole::UiSmallStrong => (FONT_UI, 10.5, 600),
        TypeRole::Value => (FONT_MONO, 11.5, 500),
        TypeRole::Title => (FONT_UI, 13.0, 600),
        TypeRole::NodeTitle => (FONT_UI, 14.0, 600),
        TypeRole::NodeLabel => (FONT_UI, 13.0, 500),
        TypeRole::Read => (FONT_UI, 13.0, 400),
        TypeRole::PageTitle => (FONT_UI, 20.0, 600),
        TypeRole::RowTitle => (FONT_UI, 12.0, 600),
    };
    let leading = match role {
        TypeRole::Read => 1.55,
        _ => 1.4,
    };
    Font {
        family,
        size,
        weight,
        line_height: (size * leading).round(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elevation {
    Flat,
    Popup,
    Dialog,
    Drag,
    /// A node card resting on the canvas.
    Node,
    /// A selected node card.
    NodeSelected,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shadow {
    pub offset_y: f32,
    pub blur: f32,
    pub color: Rgba,
}

pub fn shadow(e: Elevation) -> Option<Shadow> {
    let black = Rgba::hex(0x000000);
    match e {
        Elevation::Flat => None,
        Elevation::Popup => Some(Shadow {
            offset_y: 0.0,
            blur: 8.0,
            color: black.with_alpha(0.45),
        }),
        Elevation::Dialog => Some(Shadow {
            offset_y: 12.0,
            blur: 40.0,
            color: black.with_alpha(0.60),
        }),
        Elevation::Drag => Some(Shadow {
            offset_y: 18.0,
            blur: 48.0,
            color: black.with_alpha(0.55),
        }),
        // A soft shadow under each card; a selected card lifts a little more.
        Elevation::Node => Some(Shadow {
            offset_y: 2.0,
            blur: 10.0,
            color: black.with_alpha(0.55),
        }),
        Elevation::NodeSelected => Some(Shadow {
            offset_y: 6.0,
            blur: 20.0,
            color: black.with_alpha(0.7),
        }),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Motion {
    /// Hover, toggles: 80 ms ease-out.
    Fast,
    /// Menus, popups, palette: 140 ms ease-out with a 4 px rise.
    Pop,
    /// Indeterminate progress: 1600 ms in-out.
    Sweep,
    /// Agent edits and "what changed" fades: 2000 ms ease-out.
    Highlight,
    /// Every direct manipulation (pan, zoom, drags, wipes, sliders): never eased.
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Easing {
    EaseOut,
    EaseInOut,
}

/// `None` for direct manipulation or when reduced motion is requested (`GRAFT_REDUCED_MOTION`).
pub fn motion(m: Motion, reduced: bool) -> Option<(Duration, Easing)> {
    if reduced {
        return None;
    }
    match m {
        Motion::Fast => Some((Duration::from_millis(80), Easing::EaseOut)),
        Motion::Pop => Some((Duration::from_millis(140), Easing::EaseOut)),
        Motion::Sweep => Some((Duration::from_millis(1600), Easing::EaseInOut)),
        Motion::Highlight => Some((Duration::from_millis(2000), Easing::EaseOut)),
        Motion::None => None,
    }
}

/// Node canvas zoom range and level-of-detail bands.
pub mod zoom {
    pub const MIN: f32 = 0.1;
    pub const MAX: f32 = 2.0;
    /// At or above: real widgets inside nodes.
    pub const LOD_FULL: f32 = 0.6;
    /// At or above: painted labels and values, no widget entities.
    pub const LOD_COMPACT: f32 = 0.3;
    /// Below `LOD_COMPACT`: silhouettes (header bar + body) and straight wires.
    /// The zoom of one line of the wheel; a notch is three lines, about 12 %.
    pub const WHEEL_STEP: f32 = 1.04;
    /// A notch of the wheel, and a step of the zoom keys.
    pub const NOTCH: f32 = WHEEL_STEP * WHEEL_STEP * WHEEL_STEP;
}

/// Window-width breakpoints (logical px).
pub mod breakpoints {
    /// At or above: the wide layout (the menu row shows every menu).
    pub(crate) const WIDE: f32 = 1600.0;
    pub(crate) const MEDIUM: f32 = 1100.0;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Breakpoint {
        Wide,
        Medium,
        /// Below `MEDIUM`: tabs scroll and the title bar keeps only what fits.
        Narrow,
    }

    /// The status bar leaves readings out as the window narrows (logical px at interface scale 1): below
    /// these widths the meter bars, then RAM.
    pub const STATUS_BARS: f32 = 1240.0;
    pub const STATUS_RAM: f32 = 1060.0;

    /// The breakpoint for a window width in logical px.
    pub fn classify(width: f32) -> Breakpoint {
        if width >= WIDE {
            Breakpoint::Wide
        } else if width >= MEDIUM {
            Breakpoint::Medium
        } else {
            Breakpoint::Narrow
        }
    }
}

/// The window's regions (logical px): the bottom panel and the sidebars before the user resizes them.
pub mod dock {
    /// The bottom panel's default height: this share of the window, within the two limits.
    pub const BOTTOM_HEIGHT: f32 = 260.0;
    pub const BOTTOM_MIN_HEIGHT: f32 = 220.0;
    pub const BOTTOM_SHARE: f32 = 0.28;
    /// The left and right sidebars' default width.
    pub const SIDEBAR_WIDTH: f32 = 300.0;
    /// The right sidebar (Outputs) takes this share of the window, from `SIDEBAR_WIDTH` up to this width.
    pub const OUTPUTS_SHARE: f32 = 0.2;
    pub const OUTPUTS_WIDTH_MAX: f32 = 460.0;
    /// A sidebar is never narrower than this.
    pub const SIDEBAR_MIN: f32 = 220.0;
    /// The sidebars leave the workspace (workflow tabs and canvas) at least this much width.
    pub const WORKSPACE_MIN: f32 = 360.0;
    /// And at least this share of the window's width; the bottom panel leaves it the same share of the height.
    pub const WORKSPACE_SHARE: f32 = 0.4;
    /// The search field in a panel's row of filters; with less room the filters go to a line of their own.
    pub const SEARCH_MIN: f32 = 160.0;
    /// The width of the strip over a divider that takes the pointer.
    pub const DIVIDER_HIT: f32 = 7.0;
    /// A divider's width while the pointer is over it or drags it.
    pub const DIVIDER_ACTIVE: f32 = 3.0;
    /// A workflow tab is at least and at most this wide (a longer title is cut).
    pub const TAB_MIN_WIDTH: f32 = 96.0;
    pub const TAB_MAX_WIDTH: f32 = 240.0;
    /// The place kept free on both sides of a tab's title: the run mark; the unsaved dot, close or pin.
    pub const TAB_SLOT: f32 = 18.0;
    pub const DIRTY_DOT: f32 = 6.0;
    /// Pinned tabs stay in view at the left end while they take at most this share of the row.
    pub const TAB_PINNED_SHARE: f32 = 0.5;
    /// A tab dragged this close to an end of the row scrolls it, by this much a frame.
    pub const TAB_SCROLL_EDGE: f32 = 28.0;
    pub const TAB_SCROLL_STEP: f32 = 8.0;
    /// The width of the workflow switcher.
    pub const SWITCHER_WIDTH: f32 = 420.0;
    /// The space kept above and below the workflow switcher.
    pub const SWITCHER_TOP: f32 = 112.0;
    /// How far under the top of the window Find an Action opens.
    pub const FINDER_TOP: f32 = 72.0;
    /// The interface and recipe dialog.
    pub const DIALOG_WIDTH: f32 = 560.0;
    /// While a panel tab is dragged, a closed region shows a drop place this deep at its edge of the window.
    pub const DROP_PLACE: f32 = 120.0;
}

/// Main window geometry (logical px).
pub mod window {
    pub const DEFAULT_WIDTH: f32 = 1600.0;
    pub const DEFAULT_HEIGHT: f32 = 1000.0;
    pub const MIN_WIDTH: f32 = 900.0;
    pub const MIN_HEIGHT: f32 = 600.0;
}

/// Dialogs: how wide a question, a form and a list are. A smaller window makes them narrower.
pub mod dialog {
    pub const SMALL: f32 = 440.0;
    pub const MEDIUM: f32 = 560.0;
    pub const LARGE: f32 = 760.0;
    /// The least height a dialog beside something on screen gets; with less room it stands in the middle.
    pub const BESIDE_MIN: f32 = 180.0;
    /// How high the picture of what a question is about stands: of one thing, and of each of several.
    pub const PICTURE: f32 = 160.0;
    pub const PICTURE_SMALL: f32 = 64.0;
}

/// The Start page.
pub mod start {
    /// Under it the sections stand over the page, not in a list at the left.
    pub const NARROW: f32 = 720.0;
    pub const CONTENT_MAX: f32 = 1336.0;
    pub const SEARCH: f32 = 240.0;
    /// The least width of a template's card and of a recent workflow's.
    pub const CARD: f32 = 250.0;
    pub const RECENT: f32 = 196.0;
    pub const RECENT_PICTURE: f32 = 110.0;
    /// The card of the first picture has its own picture from this width on.
    pub const HERO: f32 = 640.0;
}

/// The model library: its cards, its lists and the downloads.
pub mod library {
    /// The tile with a maker's initials: in a list, on a card, on a download, on the model's page.
    pub const TILE_LIST: f32 = 28.0;
    pub const TILE_CARD: f32 = 32.0;
    pub const TILE_DOWNLOAD: f32 = 40.0;
    pub const TILE_PAGE: f32 = 56.0;
    /// How much of its colour fills a tile.
    pub const TILE_FILL: f32 = 0.16;
    /// The list of places at the left, and the same with icons only in a page narrower than `NARROW`.
    pub const SIDE_WIDTH: f32 = 208.0;
    pub const SIDE_ICONS: f32 = 48.0;
    pub const SIDE_ROW: f32 = 32.0;
    pub const NARROW: f32 = 720.0;
    /// What a card is at least wide, its picture's height by its width, and the same for the pictures of a page.
    pub const CARD_MIN: f32 = 260.0;
    pub const COVER_RATIO: f32 = 33.0 / 80.0;
    /// About what stands under the picture of a card is high: how long the list is before its rows were drawn.
    pub const CARD_WORDS: f32 = 165.0;
    pub const PAGE_RATIO: f32 = 0.55;
    /// The room left and right of a page, and what it takes at most.
    pub const MARGIN: f32 = 32.0;
    pub const MARGIN_NARROW: f32 = 16.0;
    /// Rows built above and below what is in view.
    pub const OVERDRAW: f32 = 200.0;
    /// Two lines of what a model is good for.
    pub const SUMMARY: f32 = 34.0;
    /// The search field, at its widest and narrowest.
    pub const SEARCH: f32 = 330.0;
    pub const SEARCH_MIN: f32 = 200.0;
    /// The right column of a model's page, the same in a middling window, and the width under which it stands below.
    pub const ASIDE: f32 = 400.0;
    pub const ASIDE_SMALL: f32 = 300.0;
    pub const ASIDE_FROM: f32 = 1040.0;
    pub const STACKED: f32 = 700.0;
    /// The three cards of a library with nothing in it.
    pub const EMPTY: f32 = 900.0;
    /// The dot of a choice of one, and the same when it is not chosen.
    pub const RADIO: f32 = 14.0;
    pub const RADIO_LINE: f32 = 4.0;
    /// The round play button and the waveform on a picture; a bar takes this much of its step.
    pub const PLAY: f32 = 30.0;
    pub const WAVE: f32 = 26.0;
    pub const WAVE_FILL: f32 = 0.6;
    /// How dark the field under words on a picture is, and how strong the words of a quiet mark.
    pub const SHADE: f32 = 0.75;
    pub const MARK_INK: f32 = 0.85;
    /// The column of sizes in a table of files.
    pub const SIZE_COLUMN: f32 = 72.0;
    /// Installed: a line of the table and its columns, and the bar of what is chosen.
    pub const TABLE_ROW: f32 = 52.0;
    /// A model in the side panel.
    pub const SIDE_ITEM: f32 = 44.0;
    pub const COL_MAKES: f32 = 130.0;
    pub const COL_SIZE: f32 = 72.0;
    pub const COL_USED: f32 = 96.0;
    pub const COL_BY: f32 = 96.0;
    pub const COL_FOLDER: f32 = 120.0;
    pub const COL_PRESS: f32 = 96.0;
    pub const CHOSEN_BAR: f32 = 48.0;
    /// The field with the icon of its kind on the page of a file without a picture.
    pub const FILE_COVER: f32 = 160.0;
}

/// The Assets tab: its cards, the page of an asset and the dialog. The list at the left and the margins are the library's.
pub mod assets {
    /// What a card is at least wide, and its picture's height by its width.
    pub const CARD_MIN: f32 = 240.0;
    pub const PICTURE_RATIO: f32 = 0.67;
    /// What stands under the picture of a card is high; the line of its tags, which every card has.
    pub const CARD_WORDS: f32 = 84.0;
    pub const TAG_ROW: f32 = 18.0;
    /// The ring round the card the keyboard is on.
    pub const RING: f32 = 2.0;
    pub const SEARCH: f32 = 280.0;
    /// Under this width of the page the list of places is a dropdown.
    pub const ONE_COLUMN: f32 = 620.0;
    /// The round play sign on a film.
    pub const PLAY: f32 = 48.0;
    /// How strong the words of a text and the names of fields are.
    pub const TEXT_INK: f32 = 0.8;
    /// How much of the colour of sounds is in the field behind a waveform, and a bar with the room after it.
    pub const WAVE_FIELD: f32 = 0.08;
    pub const WAVE_STEP: f32 = 5.0;
    /// How far an Asset node goes from another at the same place.
    pub const NODE_STEP: f32 = 40.0;
    /// The dialog: the height of a field, a file's small picture, its label, the name of an asset of one file.
    pub const FIELD: f32 = 30.0;
    pub const ROW_PICTURE: f32 = 64.0;
    pub const ROW_PICTURE_HIGH: f32 = 48.0;
    pub const ROW_LABEL: f32 = 130.0;
    pub const ROW_NAME: f32 = 200.0;
    /// The list in the question of Export Workflow before it scrolls.
    pub const SHARE_LIST_HEIGHT: f32 = 320.0;
    /// The place to drop files on, while there are none.
    pub const DROP: f32 = 96.0;
    /// Under this width of the window its fields stand under each other.
    pub const DIALOG_NARROW: f32 = 680.0;
    pub const DESCRIPTION_ROWS: usize = 6;
    pub const TAG_FIELD: f32 = 90.0;
    /// So many tags of the library are offered under the field.
    pub const TAGS_OFFERED: usize = 4;
    pub const LORA_NAME: f32 = 140.0;
    pub const LORA_STRENGTH: f32 = 64.0;
    /// The strongest a LoRA is applied, either way.
    pub const LORA_MOST: f64 = 4.0;
    /// The page of an asset: its pictures, a sound, the round button of a sound.
    pub const PAGE_PICTURE: f32 = 300.0;
    /// The shapes of a full row together: two square pictures leave room, three fill the width.
    pub const PAGE_ROW: f32 = 2.75;
    pub const PAGE_WAVE: f32 = 40.0;
    pub const PAGE_PLAY: f32 = 36.0;
    pub const PAGE_TEXT: f32 = 160.0;
    /// The page with nothing in it: its box, and its four small pictures.
    pub const EMPTY: f32 = 900.0;
    pub const EMPTY_TEXT: f32 = 560.0;
    pub const SAMPLE: f32 = 112.0;
    pub const SAMPLE_HIGH: f32 = 84.0;
    /// The sample pictures by their usual size where the page is one column.
    pub const SAMPLE_ALONE: f32 = 0.5;
    /// The small cards of the dialog that chooses an asset, and how high its list is.
    pub const CHOOSE_MIN: f32 = 150.0;
    /// How much of the window's height the grid of the picker takes at most.
    pub const CHOOSE_PART: f32 = 0.5;
    pub const CHOOSE_HIGH: f32 = 420.0;
    /// The bar with what to do with the ticked cards.
    pub const BAR: f32 = 48.0;
}

/// The Preferences window.
pub mod prefs {
    pub const WIDTH: f32 = 1000.0;
    pub const HEIGHT: f32 = 760.0;
    pub const MIN_WIDTH: f32 = 560.0;
    pub const MIN_HEIGHT: f32 = 360.0;
    /// The list of pages, and the same with icons only in a narrow window.
    pub const SIDEBAR: f32 = 216.0;
    pub const SIDEBAR_ICONS: f32 = 48.0;
    /// Under this width the list shows icons only.
    pub const NARROW: f32 = 680.0;
    /// Under this width of the page a row's controls stand under its text.
    pub const STACKED: f32 = 520.0;
    /// The widest a page gets.
    pub const PAGE_MAX: f32 = 880.0;
    /// The least height of a row.
    pub const ROW: f32 = 48.0;
}

/// Throttles that are timing tokens.
pub mod timing {
    use std::time::Duration;
    /// Letters typed on a card one after the other within this time are one word.
    pub const TYPED: Duration = Duration::from_millis(1000);
    pub const PREVIEW_MIN_INTERVAL: Duration = Duration::from_millis(250);
    pub const TOAST: Duration = Duration::from_millis(4000);
    /// How long a setting says "Saved" after a change.
    pub const SAVED_NOTE: Duration = Duration::from_millis(2500);
    /// Work in the background that takes longer than this says that it goes on.
    pub const BUSY_AFTER: Duration = Duration::from_millis(400);
    /// A key that goes down again within this time after it came up was held: X11 tells a repeat like that.
    pub const KEY_REPEAT: Duration = Duration::from_millis(20);
    /// Typing that stops for this long and goes on is a new undo step.
    pub const TYPING_PAUSE: Duration = Duration::from_millis(1000);
    /// After an edit, this long without another one until the names of assets in the texts are looked at again.
    pub const NAMES_SETTLE: Duration = Duration::from_millis(150);
    /// How often the memory picture is asked for besides the engine's change events (RAM moves without them).
    pub const MEMORY_POLL: Duration = Duration::from_millis(2000);
    /// The engine's events reach the window in batches, one in this time at most: every second frame at 60 Hz, so a
    /// chatty node leaves the frames between to what moves.
    pub const EVENT_PACE: Duration = Duration::from_millis(32);
    /// How long the resident-model card stays after the pointer left both it and the status-bar segment
    /// (moving between them crosses a frame where neither is hovered).
    pub const MEMORY_GRACE: Duration = Duration::from_millis(250);
    /// Dock layout changes are written to disk after this quiet period.
    pub const LAYOUT_SAVE_DEBOUNCE: Duration = Duration::from_millis(600);
    /// Spacing of the synthetic events the dev launcher feeds the engine bridge.
    pub const DEV_FEED_INTERVAL: Duration = Duration::from_millis(150);
    /// Frame intervals longer than this are idle gaps, not frame times (the overlay ignores them).
    pub const FRAME_IDLE_GAP: Duration = Duration::from_millis(250);
    /// The first quiet update check waits this long, for start-up work to settle.
    pub const UPDATE_FIRST_CHECK: Duration = Duration::from_secs(20);
    /// A long session looks for updates again this often.
    pub const UPDATE_RECHECK: Duration = Duration::from_secs(12 * 60 * 60);
    /// How often `--frame-log` prints the overlay readings.
    pub const FRAME_LOG_INTERVAL: Duration = Duration::from_millis(1000);
    /// How long the pointer rests on a card before its film starts.
    pub const LOOP_DELAY: Duration = Duration::from_millis(150);
    /// How long the pointer rests on a menu row before its submenu opens.
    pub const SUBMENU_DELAY: Duration = Duration::from_millis(180);
    /// How long the pointer rests on a node before its hover card appears.
    pub const HOVER_CARD_DELAY: Duration = Duration::from_millis(450);
    /// Repaint period of the first-run setup screen's elapsed-time readout.
    pub const SETUP_TICK: Duration = Duration::from_millis(1000);
    /// How long a setup screen the app opened itself shows its success before it closes.
    pub const SETUP_AUTO_CLOSE: Duration = Duration::from_millis(1500);
    /// Delay before a stage that was still unmeasured when painted is drawn once more.
    pub const STAGE_MEASURE_RETRY: Duration = Duration::from_millis(30);
    /// How often the window looks at which agents are attached (status bar, Preferences > Agents and Approvals).
    pub const AGENTS_POLL: Duration = Duration::from_millis(500);
    /// How long a Copy button in Preferences says "Copied".
    pub const COPIED_NOTE: Duration = Duration::from_millis(2000);
}
