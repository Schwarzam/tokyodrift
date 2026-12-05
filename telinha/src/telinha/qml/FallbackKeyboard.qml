import QtQuick

Column {
    id: keyboard
    AppColors { id: theme }
    property Item inputItem
    property string keyPrefix: ""
    property bool shifted: false
    property bool symbols: false
    spacing: 4

    component Key: Rectangle {
        id: key
        property string caption
        signal clicked
        width: 62
        height: 42
        radius: 6
        color: tap.pressed ? theme.selected : theme.raised
        border.color: theme.outline

        Text {
            anchors.centerIn: parent
            color: theme.ink
            text: key.caption
            font.pixelSize: 19
        }
        Accessible.role: Accessible.Button
        Accessible.name: caption
        Accessible.onPressAction: clicked()
        TapHandler { id: tap; onTapped: key.clicked() }
    }

    function insert(text) {
        if (!inputItem)
            return
        const start = inputItem.selectionStart
        const end = inputItem.selectionEnd
        const position = start < end ? start : inputItem.cursorPosition
        if (start < end)
            inputItem.remove(start, end)
        inputItem.insert(position, text)
        inputItem.cursorPosition = position + text.length
        inputItem.forceActiveFocus()
    }

    function backspace() {
        if (!inputItem)
            return
        const start = inputItem.selectionStart
        const end = inputItem.selectionEnd
        if (start < end)
            inputItem.remove(start, end)
        else if (inputItem.cursorPosition > 0)
            inputItem.remove(inputItem.cursorPosition - 1, inputItem.cursorPosition)
        inputItem.forceActiveFocus()
    }

    function reset() {
        shifted = false
        symbols = false
    }

    Repeater {
        model: keyboard.symbols ? ["1234567890", "!@#$%^&*()", "-_=+[]{}|", ";:'\",.<>/?", "`~\\"]
                                : ["1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm", "áéíóúçãõ"]
        delegate: Row {
            required property string modelData
            id: keyRow
            spacing: 5
            Repeater {
                model: keyRow.modelData.split("")
                delegate: Key {
                    required property string modelData
                    objectName: keyboard.keyPrefix + modelData
                    caption: keyboard.shifted && !keyboard.symbols ? modelData.toUpperCase() : modelData
                    onClicked: keyboard.insert(caption)
                }
            }
        }
    }

    Row {
        spacing: 5
        Key {
            width: 90
            caption: keyboard.shifted ? "SHIFT" : "Shift"
            onClicked: keyboard.shifted = !keyboard.shifted
        }
        Key {
            width: 110
            caption: keyboard.symbols ? "ABC" : "123 / #"
            onClicked: keyboard.symbols = !keyboard.symbols
        }
        Key { width: 280; caption: "Espaço"; onClicked: keyboard.insert(" ") }
        Key {
            objectName: keyboard.keyPrefix + "Backspace"
            width: 140
            caption: "⌫  Apagar"
            onClicked: keyboard.backspace()
        }
    }
}
