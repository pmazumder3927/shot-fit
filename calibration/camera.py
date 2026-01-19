"""Camera calibration loader and utilities."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class CameraCalibration:
    """Camera calibration data container."""

    camera_matrix: np.ndarray  # 3x3 intrinsic matrix (K)
    dist_coeffs: np.ndarray  # Distortion coefficients
    image_size: Optional[Tuple[int, int]] = None  # (width, height)

    @property
    def fx(self) -> float:
        """Focal length in x (pixels)."""
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        """Focal length in y (pixels)."""
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        """Principal point x coordinate (pixels)."""
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        """Principal point y coordinate (pixels)."""
        return float(self.camera_matrix[1, 2])

    @property
    def focal_length(self) -> float:
        """Average focal length (pixels)."""
        return (self.fx + self.fy) / 2.0

    @classmethod
    def from_opencv_file(cls, filepath: str | Path) -> "CameraCalibration":
        """Load calibration from OpenCV YAML/XML file.

        Args:
            filepath: Path to OpenCV calibration file (.yaml, .yml, or .xml)

        Returns:
            CameraCalibration instance

        Raises:
            FileNotFoundError: If calibration file doesn't exist
            ValueError: If required calibration data is missing
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Calibration file not found: {filepath}")

        fs = cv2.FileStorage(str(filepath), cv2.FILE_STORAGE_READ)

        if not fs.isOpened():
            raise ValueError(f"Failed to open calibration file: {filepath}")

        try:
            # Try common node names for camera matrix
            camera_matrix = None
            for name in ["camera_matrix", "K", "cameraMatrix", "intrinsic_matrix"]:
                node = fs.getNode(name)
                if not node.empty():
                    camera_matrix = node.mat()
                    break

            if camera_matrix is None:
                raise ValueError(
                    "Camera matrix not found. Expected one of: "
                    "camera_matrix, K, cameraMatrix, intrinsic_matrix"
                )

            # Try common node names for distortion coefficients
            dist_coeffs = None
            for name in [
                "distortion_coefficients",
                "dist_coeffs",
                "D",
                "distCoeffs",
            ]:
                node = fs.getNode(name)
                if not node.empty():
                    dist_coeffs = node.mat()
                    break

            if dist_coeffs is None:
                # Default to no distortion if not found
                dist_coeffs = np.zeros(5)

            # Ensure correct shapes
            camera_matrix = np.array(camera_matrix, dtype=np.float64).reshape(3, 3)
            dist_coeffs = np.array(dist_coeffs, dtype=np.float64).flatten()

            # Try to get image size
            image_size = None
            width_node = fs.getNode("image_width")
            height_node = fs.getNode("image_height")
            if not width_node.empty() and not height_node.empty():
                image_size = (int(width_node.real()), int(height_node.real()))

            return cls(
                camera_matrix=camera_matrix,
                dist_coeffs=dist_coeffs,
                image_size=image_size,
            )

        finally:
            fs.release()

    @classmethod
    def from_json_file(cls, filepath: str | Path) -> "CameraCalibration":
        """Load calibration from JSON file.

        Supports the calibration JSON format with opencv-matrix style data arrays.

        Args:
            filepath: Path to JSON calibration file

        Returns:
            CameraCalibration instance

        Raises:
            FileNotFoundError: If calibration file doesn't exist
            ValueError: If required calibration data is missing
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Calibration file not found: {filepath}")

        with open(filepath, "r") as f:
            data = json.load(f)

        # Parse camera matrix
        camera_matrix = None
        for key in ["camera_matrix", "K", "cameraMatrix", "intrinsic_matrix"]:
            if key in data:
                mat_data = data[key]
                if isinstance(mat_data, dict) and "data" in mat_data:
                    # OpenCV-matrix style format
                    rows = mat_data.get("rows", 3)
                    cols = mat_data.get("cols", 3)
                    camera_matrix = np.array(mat_data["data"], dtype=np.float64).reshape(rows, cols)
                elif isinstance(mat_data, list):
                    camera_matrix = np.array(mat_data, dtype=np.float64).reshape(3, 3)
                break

        if camera_matrix is None:
            raise ValueError(
                "Camera matrix not found. Expected one of: "
                "camera_matrix, K, cameraMatrix, intrinsic_matrix"
            )

        # Parse distortion coefficients
        dist_coeffs = None
        for key in ["distortion_coefficients", "dist_coeffs", "D", "distCoeffs"]:
            if key in data:
                dist_data = data[key]
                if isinstance(dist_data, dict) and "data" in dist_data:
                    dist_coeffs = np.array(dist_data["data"], dtype=np.float64).flatten()
                elif isinstance(dist_data, list):
                    dist_coeffs = np.array(dist_data, dtype=np.float64).flatten()
                break

        if dist_coeffs is None:
            dist_coeffs = np.zeros(5)

        # Parse image size
        image_size = None
        if "img_size" in data:
            size_data = data["img_size"]
            if isinstance(size_data, dict) and "data" in size_data:
                size_arr = size_data["data"]
                image_size = (int(size_arr[0]), int(size_arr[1]))
            elif isinstance(size_data, list):
                image_size = (int(size_data[0]), int(size_data[1]))
        elif "image_width" in data and "image_height" in data:
            image_size = (int(data["image_width"]), int(data["image_height"]))

        return cls(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            image_size=image_size,
        )

    @classmethod
    def from_file(cls, filepath: str | Path) -> "CameraCalibration":
        """Load calibration from file, auto-detecting format.

        Supports:
        - JSON files (.json)
        - OpenCV YAML/XML files (.yaml, .yml, .xml)

        Args:
            filepath: Path to calibration file

        Returns:
            CameraCalibration instance

        Raises:
            FileNotFoundError: If calibration file doesn't exist
            ValueError: If file format is unknown or data is missing
        """
        filepath = Path(filepath)
        suffix = filepath.suffix.lower()

        if suffix == ".json":
            return cls.from_json_file(filepath)
        elif suffix in (".yaml", ".yml", ".xml"):
            return cls.from_opencv_file(filepath)
        else:
            # Try to detect format from content
            try:
                with open(filepath, "r") as f:
                    content = f.read(100)
                if content.strip().startswith("{"):
                    return cls.from_json_file(filepath)
                else:
                    return cls.from_opencv_file(filepath)
            except Exception:
                raise ValueError(
                    f"Unknown calibration file format: {suffix}. "
                    "Supported: .json, .yaml, .yml, .xml"
                )

    def undistort_points(self, points: np.ndarray) -> np.ndarray:
        """Undistort 2D image points.

        Args:
            points: Nx2 array of image points

        Returns:
            Nx2 array of undistorted points
        """
        points = np.array(points, dtype=np.float64)
        if points.ndim == 1:
            points = points.reshape(1, 2)

        # cv2.undistortPoints expects Nx1x2 input
        points_reshaped = points.reshape(-1, 1, 2)
        undistorted = cv2.undistortPoints(
            points_reshaped,
            self.camera_matrix,
            self.dist_coeffs,
            P=self.camera_matrix,
        )
        return undistorted.reshape(-1, 2)

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """Undistort an image.

        Args:
            image: Input image

        Returns:
            Undistorted image
        """
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs)

    def project_points(
        self,
        points_3d: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
    ) -> np.ndarray:
        """Project 3D points to 2D image coordinates.

        Args:
            points_3d: Nx3 array of 3D points
            rvec: Rotation vector (3,)
            tvec: Translation vector (3,)

        Returns:
            Nx2 array of 2D image points
        """
        points_3d = np.array(points_3d, dtype=np.float64).reshape(-1, 3)
        rvec = np.array(rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.array(tvec, dtype=np.float64).reshape(3, 1)

        points_2d, _ = cv2.projectPoints(
            points_3d,
            rvec,
            tvec,
            self.camera_matrix,
            self.dist_coeffs,
        )
        return points_2d.reshape(-1, 2)

    def pixel_to_ray(self, u: float, v: float) -> np.ndarray:
        """Convert pixel coordinates to a normalized ray direction.

        Args:
            u: Pixel x coordinate
            v: Pixel y coordinate

        Returns:
            Normalized 3D ray direction in camera frame
        """
        # Undistort the point
        undistorted = self.undistort_points(np.array([[u, v]]))[0]

        # Convert to normalized camera coordinates
        x = (undistorted[0] - self.cx) / self.fx
        y = (undistorted[1] - self.cy) / self.fy
        z = 1.0

        # Normalize to unit vector
        ray = np.array([x, y, z])
        return ray / np.linalg.norm(ray)
