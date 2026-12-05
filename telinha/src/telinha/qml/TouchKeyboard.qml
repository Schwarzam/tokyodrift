import QtQuick

Item {
    id: keyboard
    required property Item inputItem
    property string keyPrefix: ""
    width: 670
    implicitHeight: keys.item ? keys.item.height : 0
    height: implicitHeight

    onInputItemChanged: {
        if (keys.item && !keyboardNative)
            keys.item.inputItem = inputItem
    }

    function reset() {
        if (keys.item && keys.item.reset)
            keys.item.reset()
    }

    Loader {
        id: keys
        width: parent.width
        source: keyboardNative ? "QtKeyboard.qml" : "FallbackKeyboard.qml"
        onLoaded: {
            if (!keyboardNative) {
                item.inputItem = keyboard.inputItem
                item.keyPrefix = keyboard.keyPrefix
            }
        }
    }
}
