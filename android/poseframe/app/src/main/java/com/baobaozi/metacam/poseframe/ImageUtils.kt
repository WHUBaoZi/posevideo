package com.baobaozi.metacam.poseframe

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import java.io.ByteArrayOutputStream

data class CopiedYuvPlane(
    val bytes: ByteArray,
    val rowStride: Int,
    val pixelStride: Int,
)

data class CopiedYuv420Frame(
    val width: Int,
    val height: Int,
    val timestampNs: Long,
    val planes: List<CopiedYuvPlane>,
)

object ImageUtils {
    fun copyYuv420888(image: Image): CopiedYuv420Frame {
        require(image.format == ImageFormat.YUV_420_888) {
            "Expected YUV_420_888 image, got format=${image.format}"
        }
        return CopiedYuv420Frame(
            width = image.width,
            height = image.height,
            timestampNs = image.timestamp,
            planes = image.planes.map { plane ->
                val buffer = plane.buffer.duplicate().apply { rewind() }
                val bytes = ByteArray(buffer.remaining())
                buffer.get(bytes)
                CopiedYuvPlane(bytes, plane.rowStride, plane.pixelStride)
            },
        )
    }

    fun yuv420ToJpeg(frame: CopiedYuv420Frame, quality: Int = 94): ByteArray {
        require(frame.planes.size == 3) { "Expected three YUV planes" }
        val nv21 = yuv420ToNv21(frame)
        val yuvImage = YuvImage(nv21, ImageFormat.NV21, frame.width, frame.height, null)
        return ByteArrayOutputStream().also { out ->
            check(yuvImage.compressToJpeg(Rect(0, 0, frame.width, frame.height), quality, out)) {
                "YUV JPEG compression failed"
            }
        }.toByteArray()
    }

    private fun yuv420ToNv21(frame: CopiedYuv420Frame): ByteArray {
        val ySize = frame.width * frame.height
        val output = ByteArray(ySize + ySize / 2)
        copyPlane(frame.planes[0], frame.width, frame.height, output, 0, 1)

        val chromaWidth = frame.width / 2
        val chromaHeight = frame.height / 2
        val u = planeToBytes(frame.planes[1], chromaWidth, chromaHeight)
        val v = planeToBytes(frame.planes[2], chromaWidth, chromaHeight)
        var offset = ySize
        for (index in u.indices) {
            output[offset++] = v[index]
            output[offset++] = u[index]
        }
        return output
    }

    private fun copyPlane(
        plane: CopiedYuvPlane,
        width: Int,
        height: Int,
        output: ByteArray,
        outputOffset: Int,
        outputPixelStride: Int,
    ) {
        var outputIndex = outputOffset
        for (y in 0 until height) {
            val rowOffset = y * plane.rowStride
            for (x in 0 until width) {
                val inputIndex = rowOffset + x * plane.pixelStride
                if (inputIndex >= plane.bytes.size) return
                output[outputIndex] = plane.bytes[inputIndex]
                outputIndex += outputPixelStride
            }
        }
    }

    private fun planeToBytes(plane: CopiedYuvPlane, width: Int, height: Int): ByteArray {
        val output = ByteArray(width * height)
        var outputIndex = 0
        for (y in 0 until height) {
            val rowOffset = y * plane.rowStride
            for (x in 0 until width) {
                val inputIndex = rowOffset + x * plane.pixelStride
                if (inputIndex >= plane.bytes.size) return output
                output[outputIndex++] = plane.bytes[inputIndex]
            }
        }
        return output
    }
}
