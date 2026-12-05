import QtQuick

QtObject {
    readonly property color background: appearance.bright ? "#e8f0f4" : "#080d14"
    readonly property color surface: appearance.bright ? "#ffffff" : "#111b27"
    readonly property color raised: appearance.bright ? "#f0f6f8" : "#1a2a39"
    readonly property color outline: appearance.bright ? "#c1d4dc" : "#294051"
    readonly property color track: appearance.bright ? "#c9dce2" : "#304354"
    readonly property color ink: appearance.bright ? "#142d3a" : "#f2f7fb"
    readonly property color muted: appearance.bright ? "#506b78" : "#92aaba"
    readonly property color accent: appearance.bright ? "#007d70" : "#53e5cf"
    readonly property color warning: appearance.bright ? "#a45200" : "#ffb86b"
    readonly property color selected: appearance.bright ? "#d4ece7" : "#1c4a4d"
}
