// Open ONE camera by its AVFoundation unique ID and pipe its frames to stdout.
//
// Why: our two ELP cameras are both called "Global Shutter Camera", and ffmpeg can only pick a camera by name
// (prefix match) or by an index that reorders. The unique ID is the only thing that tells them apart.
//
//   avcap --list                         JSON lines: name, id, model, usb (external cameras only, never the iPhone)
//   avcap --modes <id>                   JSON lines: w, h, fps for every mode the camera offers
//   avcap <id> <width> <height> <fps>    frames on stdout until killed
//
// Each frame on stdout: "FRM1", uint32 width, uint32 height, float64 pts (s, host clock, AVFoundation's
// presentation time), then width*height*3/2 bytes of NV12 (Y plane, then interleaved UV), rows packed.
// Late frames are discarded inside AVFoundation (alwaysDiscardsLateVideoFrames), so a slow reader loses frames
// rather than building a queue. Built by fr3/cams/avcam.py on first use.

import AVFoundation
import CoreMedia
import Foundation

func err(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }

func externalCameras() -> [AVCaptureDevice] {
    let found = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified).devices
    // Never the iPhone (Continuity Camera), whatever it is called.
    return found.filter { d in
        if #available(macOS 13.0, *) { if d.isContinuityCamera { return false } }
        let n = (d.localizedName + " " + d.modelID).lowercased()
        return !(n.contains("iphone") || n.contains("continuity") || n.contains("desk view"))
    }
}

func json(_ o: [String: Any]) -> String {
    String(data: try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]), encoding: .utf8)!
}

let args = CommandLine.arguments
if args.count == 2 && args[1] == "--list" {
    for d in externalCameras() { print(json(["name": d.localizedName, "id": d.uniqueID, "model": d.modelID])) }
    exit(0)
}

func device(_ id: String) -> AVCaptureDevice {
    guard let d = externalCameras().first(where: { $0.uniqueID == id }) else { err("no external camera with id \(id)"); exit(2) }
    return d
}

if args.count == 3 && args[1] == "--modes" {
    for f in device(args[2]).formats {
        let dim = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        for r in f.videoSupportedFrameRateRanges {
            print(json(["w": Int(dim.width), "h": Int(dim.height), "fps_lo": r.minFrameRate, "fps_hi": r.maxFrameRate]))
        }
    }
    exit(0)
}

guard args.count == 5, let W = Int32(args[2]), let H = Int32(args[3]), let FPS = Double(args[4]) else {
    err("usage: avcap --list | --modes <id> | <id> <width> <height> <fps>"); exit(2)
}
// Quit when the program that started us is gone (crashed, killed, or quit without stopping us): an orphan helper keeps
// the camera, and every later program gets no pictures from it (2026-12-20: a calibration that stopped on an error
// left Camera B held, so the next one stopped too). Checked twice a second, from before the camera opens.
let parentPid = getppid()
let parentWatch = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "parent"))
parentWatch.schedule(deadline: .now() + 0.5, repeating: 0.5)
parentWatch.setEventHandler { if getppid() != parentPid { exit(0) } }
parentWatch.resume()

let cam = device(args[1])

// The mode: this size, and the frame-rate range closest to the asked rate.
var pick: (AVCaptureDevice.Format, AVFrameRateRange)? = nil
for f in cam.formats {
    let dim = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
    guard dim.width == W && dim.height == H else { continue }
    for r in f.videoSupportedFrameRateRanges {
        if pick == nil || abs(r.maxFrameRate - FPS) < abs(pick!.1.maxFrameRate - FPS) { pick = (f, r) }
    }
}
guard let (format, range) = pick, abs(range.maxFrameRate - FPS) < 1.0 else { err("no \(W)x\(H) mode at \(FPS) fps"); exit(3) }

final class Sink: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let out = FileHandle.standardOutput
    func captureOutput(_ o: AVCaptureOutput, didOutput sb: CMSampleBuffer, from c: AVCaptureConnection) {
        guard let px = CMSampleBufferGetImageBuffer(sb) else { return }
        let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb))
        CVPixelBufferLockBaseAddress(px, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(px, .readOnly) }
        let w = CVPixelBufferGetWidth(px), h = CVPixelBufferGetHeight(px)
        var d = Data(capacity: 20 + w * h * 3 / 2)
        d.append("FRM1".data(using: .ascii)!)
        var w32 = UInt32(w), h32 = UInt32(h), p64 = pts
        withUnsafeBytes(of: &w32) { d.append(contentsOf: $0) }
        withUnsafeBytes(of: &h32) { d.append(contentsOf: $0) }
        withUnsafeBytes(of: &p64) { d.append(contentsOf: $0) }
        for (plane, rows) in [(0, h), (1, h / 2)] {
            let base = CVPixelBufferGetBaseAddressOfPlane(px, plane)!.assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(px, plane)
            for y in 0..<rows { d.append(base + y * stride, count: w) }
        }
        do { try out.write(contentsOf: d) } catch { exit(0) }  // reader went away
    }
}

let session = AVCaptureSession()
session.beginConfiguration()
let input = try! AVCaptureDeviceInput(device: cam)
session.addInput(input)
let output = AVCaptureVideoDataOutput()
output.alwaysDiscardsLateVideoFrames = true
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                        kCVPixelBufferWidthKey as String: Int(W), kCVPixelBufferHeightKey as String: Int(H)]
let sink = Sink()
output.setSampleBufferDelegate(sink, queue: DispatchQueue(label: "frames"))
session.addOutput(output)
try! cam.lockForConfiguration()
cam.activeFormat = format
cam.activeVideoMinFrameDuration = range.minFrameDuration
cam.activeVideoMaxFrameDuration = range.minFrameDuration
session.commitConfiguration()
session.startRunning()
cam.unlockForConfiguration()  // held through startRunning so the session cannot change the mode
err("avcap: \(cam.localizedName) \(cam.uniqueID) \(W)x\(H) at \(range.maxFrameRate) fps")
signal(SIGTERM) { _ in exit(0) }
RunLoop.main.run()
