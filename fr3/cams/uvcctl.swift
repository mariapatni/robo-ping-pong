// UVC camera controls the macOS camera API does not offer: exposure time and auto-exposure mode, by USB control
// requests to the camera's Camera Terminal (the standard UVC controls every webcam has).
//
//   swiftc -O fr3/cams/uvcctl.swift -o out/fr3/cams/bin/uvcctl
//   out/fr3/cams/bin/uvcctl <locationID hex, e.g. 0x00210000> get
//   out/fr3/cams/bin/uvcctl 0x00210000 auto                 # auto exposure (aperture priority)
//   out/fr3/cams/bin/uvcctl 0x00210000 manual <exposure in 100 us units> [gain]
//   out/fr3/cams/bin/uvcctl 0x00210000 wb [auto | <kelvin>] # white balance: read it, let the camera choose, or hold it
//   out/fr3/cams/bin/uvcctl 0x00210000 serve                # stdin lines "e <n>" / "auto" / "get"; answers "ok <ms>"
//
// The camera is picked by USB location (the same number as the end of its AVFoundation unique id), so the two ELPs
// with one name and one serial are told apart. It sends control requests only: it never opens the video stream.
import Foundation
import IOKit
import IOKit.usb
import IOUSBHost

let SET_CUR: UInt8 = 0x01, GET_CUR: UInt8 = 0x81, GET_MIN: UInt8 = 0x82, GET_MAX: UInt8 = 0x83, GET_RES: UInt8 = 0x84
let CT_AE_MODE: UInt16 = 0x02, CT_EXPOSURE_ABS: UInt16 = 0x04

func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(1) }

let args = CommandLine.arguments
guard args.count >= 3, let loc = UInt32(args[1].replacingOccurrences(of: "0x", with: ""), radix: 16) else {
  fail("usage: uvcctl <locationID> get | auto | manual <100us units>")
}

// find the USB device at that location
var service: io_service_t = 0
let match = IOServiceMatching("IOUSBHostDevice") as NSMutableDictionary
var it: io_iterator_t = 0
IOServiceGetMatchingServices(kIOMainPortDefault, match, &it)
while case let s = IOIteratorNext(it), s != 0 {
  if let v = IORegistryEntryCreateCFProperty(s, "locationID" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? NSNumber,
     v.uint32Value == loc { service = s; break }
  IOObjectRelease(s)
}
if service == 0 { fail("no USB device at location \(args[1])") }

let dev: IOUSBHostDevice
do { dev = try IOUSBHostDevice(__ioService: service, options: [], queue: nil, interestHandler: nil) } catch { fail("cannot open device: \(error)") }

// the Video Control interface and its Camera Terminal id, from the configuration descriptor
let cfg = dev.configurationDescriptor!
let total = Int(cfg.pointee.wTotalLength)
let raw = UnsafeRawPointer(cfg)
var p = 0, vcIf: UInt8 = 0, inVC = false, terminal: UInt8 = 0, procUnit: UInt8 = 0
while p + 2 <= total {
  let len = Int(raw.load(fromByteOffset: p, as: UInt8.self)), type = raw.load(fromByteOffset: p + 1, as: UInt8.self)
  if len == 0 { break }
  if type == 4 {  // interface
    let cls = raw.load(fromByteOffset: p + 5, as: UInt8.self), sub = raw.load(fromByteOffset: p + 6, as: UInt8.self)
    inVC = cls == 0x0E && sub == 0x01
    if inVC { vcIf = raw.load(fromByteOffset: p + 2, as: UInt8.self) }
  } else if type == 0x24 && inVC && len >= 8 {  // class-specific VC descriptor
    let subtype = raw.load(fromByteOffset: p + 2, as: UInt8.self)
    let ttype = UInt16(raw.load(fromByteOffset: p + 4, as: UInt8.self)) | UInt16(raw.load(fromByteOffset: p + 5, as: UInt8.self)) << 8
    if subtype == 0x02 && ttype == 0x0201 { terminal = raw.load(fromByteOffset: p + 3, as: UInt8.self) }
    if subtype == 0x05 { procUnit = raw.load(fromByteOffset: p + 3, as: UInt8.self) }
  }
  p += len
}
if terminal == 0 { fail("no camera terminal in the descriptors") }

let PU_GAIN: UInt16 = 0x04, PU_WB: UInt16 = 0x0A, PU_WB_AUTO: UInt16 = 0x0B

func request(_ req: UInt8, _ sel: UInt16, _ n: Int, _ value: Int = 0, unit: UInt8? = nil) -> Int? {
  var r = IOUSBDeviceRequest()
  r.bmRequestType = req == SET_CUR ? 0x21 : 0xA1
  r.bRequest = req
  r.wValue = sel << 8
  r.wIndex = UInt16(unit ?? terminal) << 8 | UInt16(vcIf)
  r.wLength = UInt16(n)
  let data = NSMutableData(length: n)!
  if req == SET_CUR { var v = value; data.replaceBytes(in: NSRange(location: 0, length: n), withBytes: &v) }
  var done = 0
  do { try dev.__send(r, data: data, bytesTransferred: &done, completionTimeout: 1.0) } catch { return nil }
  var out = 0
  withUnsafeMutableBytes(of: &out) { b in data.getBytes(b.baseAddress!, length: n) }
  return out
}

func show() {
  let mode = request(GET_CUR, CT_AE_MODE, 1)
  let names = [1: "manual", 2: "auto", 4: "shutter priority", 8: "aperture priority"]
  print("{\"terminal\": \(terminal), \"vc_interface\": \(vcIf), \"ae_mode\": \(mode ?? -1), \"ae_mode_name\": \"\(mode.flatMap { names[$0] } ?? "?")\", " +
        "\"exposure_100us\": \(request(GET_CUR, CT_EXPOSURE_ABS, 4) ?? -1), \"min\": \(request(GET_MIN, CT_EXPOSURE_ABS, 4) ?? -1), " +
        "\"max\": \(request(GET_MAX, CT_EXPOSURE_ABS, 4) ?? -1), \"res\": \(request(GET_RES, CT_EXPOSURE_ABS, 4) ?? -1), " +
        "\"gain\": \(request(GET_CUR, PU_GAIN, 2, unit: procUnit) ?? -1), \"gain_min\": \(request(GET_MIN, PU_GAIN, 2, unit: procUnit) ?? -1), " +
        "\"gain_max\": \(request(GET_MAX, PU_GAIN, 2, unit: procUnit) ?? -1)}")
}

switch args[2] {
case "get": show()
case "auto":
  if request(SET_CUR, CT_AE_MODE, 1, 8) == nil && request(SET_CUR, CT_AE_MODE, 1, 2) == nil { fail("camera refused auto exposure") }
  show()
case "manual":
  guard args.count >= 4, let e = Int(args[3]) else { fail("manual needs an exposure in 100 us units") }
  if request(SET_CUR, CT_AE_MODE, 1, 1) == nil { fail("camera refused manual mode") }
  if request(SET_CUR, CT_EXPOSURE_ABS, 4, e) == nil { fail("camera refused exposure \(e)") }
  if args.count >= 5, let g = Int(args[4]), request(SET_CUR, PU_GAIN, 2, g, unit: procUnit) == nil { fail("camera refused gain \(g)") }
  show()
case "wb":
  if args.count >= 4 {
    if args[3] == "auto" { if request(SET_CUR, PU_WB_AUTO, 1, 1, unit: procUnit) == nil { fail("camera refused auto white balance") } }
    else {
      guard let k = Int(args[3]) else { fail("wb needs auto or a colour temperature") }
      if request(SET_CUR, PU_WB_AUTO, 1, 0, unit: procUnit) == nil { fail("camera refused manual white balance") }
      if request(SET_CUR, PU_WB, 2, k, unit: procUnit) == nil { fail("camera refused white balance \(k)") }
    }
  }
  print("{\"wb_auto\": \(request(GET_CUR, PU_WB_AUTO, 1, unit: procUnit) ?? -1), \"wb\": \(request(GET_CUR, PU_WB, 2, unit: procUnit) ?? -1), " +
        "\"wb_min\": \(request(GET_MIN, PU_WB, 2, unit: procUnit) ?? -1), \"wb_max\": \(request(GET_MAX, PU_WB, 2, unit: procUnit) ?? -1), \"wb_res\": \(request(GET_RES, PU_WB, 2, unit: procUnit) ?? -1)}")
case "serve":  // one process, many changes: for switching exposure frame by frame
  if request(SET_CUR, CT_AE_MODE, 1, 1) == nil { fail("camera refused manual mode") }
  setvbuf(stdout, nil, _IOLBF, 0)
  while let line = readLine() {
    let t0 = DispatchTime.now().uptimeNanoseconds
    let w = line.split(separator: " ")
    var ok = true
    if w.first == "e", w.count == 2, let e = Int(w[1]) { ok = request(SET_CUR, CT_EXPOSURE_ABS, 4, e) != nil }
    else if w.first == "auto" { ok = request(SET_CUR, CT_AE_MODE, 1, 8) != nil }
    else if w.first == "get" { show(); continue }
    print("\(ok ? "ok" : "fail") \(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)")
  }
default: fail("get | auto | manual <n> | wb [auto | <kelvin>] | serve")
}
