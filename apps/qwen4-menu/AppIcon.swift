// SPDX-License-Identifier: Apache-2.0
import AppKit

let output = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)

func render(pixels: Int) throws -> Data {
    let bitmap = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    let context = NSGraphicsContext(bitmapImageRep: bitmap)!
    NSGraphicsContext.saveGraphicsState()
    defer { NSGraphicsContext.restoreGraphicsState() }
    NSGraphicsContext.current = context
    let scale = CGFloat(pixels) / 1024
    context.cgContext.scaleBy(x: scale, y: scale)
    let background = NSBezierPath(
        roundedRect: NSRect(x: 88, y: 88, width: 848, height: 848),
        xRadius: 192, yRadius: 192
    )
    NSGradient(colors: [
        NSColor(srgbRed: 0.21, green: 0.11, blue: 0.55, alpha: 1),
        NSColor(srgbRed: 0.34, green: 0.25, blue: 0.88, alpha: 1),
        NSColor(srgbRed: 0.19, green: 0.55, blue: 1, alpha: 1),
    ])!.draw(in: background, angle: 135)

    let ring = NSBezierPath(ovalIn: NSRect(x: 277, y: 301, width: 444, height: 444))
    NSColor.white.setStroke()
    ring.lineWidth = 91
    ring.stroke()

    let tail = NSBezierPath()
    tail.move(to: NSPoint(x: 570, y: 453))
    tail.line(to: NSPoint(x: 751, y: 272))
    tail.lineCapStyle = .round
    tail.lineWidth = 92
    tail.stroke()

    if pixels >= 32 {
        NSColor(srgbRed: 0.46, green: 0.93, blue: 1, alpha: 1).setStroke()
        let arc = NSBezierPath()
        arc.appendArc(withCenter: NSPoint(x: 499, y: 523), radius: 107, startAngle: 58, endAngle: 197)
        arc.lineCapStyle = .round
        arc.lineWidth = 36
        arc.stroke()
    }
    return bitmap.representation(using: .png, properties: [:])!
}

for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let name = "icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
        try render(pixels: size * scale).write(to: output.appendingPathComponent(name))
    }
}
