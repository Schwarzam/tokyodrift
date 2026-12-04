import QtQuick

Column {
    id: keyboard
    required property Item inputItem
    property string keyPrefix: ""
    property bool shifted: false
    property bool symbols: false
    spacing: 4

    component Key: Rectangle {
        id: key
        property string caption
        signal clicked
        width: 62
        height: 32
        radius: 6
        color: tap.pressed ? "#d0e1f6" : "#f7f9fc"
        border.color: "#d7e0e9"

        Text {
            anchors.centerIn: parent
            color: "#13253b"
            text: key.caption
            font.pixelSize: 17
        }
        Accessible.role: Accessible.Button
        Accessible.name: caption
        Accessible.onPressAction: clicked()
        TapHandler { id: tap; onTapped: key.clicked() }
    }

    function insert(text) {
        inputItem.remove(inputItem.selectionStart, inputItem.selectionEnd)
        inputItem.insert(inputItem.cursorPosition, text)
    }

    function reset() {
        shifted = false
        symbols = false
    }

    Repeater {
        model: keyboard.symbols ? ["!@#$%^&*()", "-_=+[]{}|", ";:'\",.<>/?", "`~\\"]
                                : ["1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm"]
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
            width: 100
            caption: keyboard.shifted ? "SHIFT" : "Shift"
            onClicked: keyboard.shifted = !keyboard.shifted
        }
        Key {
            width: 100
            caption: keyboard.symbols ? "ABC" : "123 / #"
            onClicked: keyboard.symbols = !keyboard.symbols
        }
        Key { width: 200; caption: "Espaço"; onClicked: keyboard.insert(" ") }
        Key { width: 120; caption: "Apagar"; onClicked: keyboard.inputItem.backspace() }
    }
}
