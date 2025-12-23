/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/helper/om2/zip_archive.h"

#include <fstream>
#include <iostream>
#include <array>
#include <vector>

#include "framework/common/debug/log.h"
#include "common/checker.h"
#include "mmpa/mmpa_api.h"
#include "graph/utils/file_utils.h"
#include "ge_common/string_util.h"

namespace ge {
namespace {
constexpr uint32_t kMaxFileNameLength = 1024U;  // same as UNZ_MAXFILENAMEINZIP
constexpr size_t kBufSize = 16384UL;            // same as UNZ_BUFSIZE
constexpr uint32_t kMaxWriteSize = std::numeric_limits<uint32_t>::max();
std::string ParentDirectory(const std::string &filepath) {
  size_t last_slash = filepath.find_last_of('/');
  if (last_slash != std::string::npos) {
    return filepath.substr(0, last_slash);
  }
  return "";
}

bool MakeSureDirExists(const std::string &file_path) {
  const auto parent_dir = ParentDirectory(file_path);
  GE_ASSERT(!parent_dir.empty());
  if (mmAccess2(parent_dir.c_str(), M_F_OK) != EN_OK) {
    GE_ASSERT_TRUE(CreateDir(parent_dir) == 0);
  }
  return true;
}

std::string GetBaseName(const std::string &path) {
  if (path.empty()) {
    return "";
  }

  const auto pos_slash = path.find_last_of('/');
  std::string file_name = (pos_slash == std::string::npos) ? path : path.substr(pos_slash + 1);

  if (file_name.empty()) {
    return "";
  }

  const auto pos_dot = file_name.find_last_of('.');
  if (pos_dot == std::string::npos || pos_dot == 0) return file_name;

  return file_name.substr(0, pos_dot);
}

// The following functions are used to support random access to files in a zip.
// Central directory file header (CD)
constexpr uint32_t kCdHeaderFixedSize = 46U;
constexpr uint32_t kCdCompressedSizeOffset = 20U;
constexpr uint32_t kCdUncompressedSizeOffset = 24U;
constexpr uint32_t kCdFileNameLenOffset = 28U;
constexpr uint32_t kCdExtraLenOffset = 30U;
constexpr uint32_t kCdLocalFileHeaderOffset = 42U;
constexpr uint32_t kCdHeaderMagicNum = 0x02014b50;
constexpr uint16_t kCdExtraMagicNum = 0x0001;
// Local file header (LF)
constexpr uint16_t kLfHeaderFixedSize = 30U;
constexpr uint32_t kLfNameLenOffset = 26U;
constexpr uint32_t kLfExtraLenOffset = 28U;
constexpr uint32_t kLfHeaderMagicNum = 0x04034b50;

struct ZipEntryInfo {
  // Size of compressed data in bytes (actual length stored in file)
  uint64_t compressed_size;
  // Size of data after decompression in bytes
  uint64_t uncompressed_size;
  // File offset to the Local File Header for an entry
  uint64_t local_file_header_offset;
};

uint16_t ReadLE16(const char_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLE32(const char_t *p) {
  return static_cast<uint32_t>(ReadLE16(p)) | (static_cast<uint32_t>(ReadLE16(p + 2)) << 16);
}

uint64_t ReadLE64(const char_t *p) {
  return static_cast<uint64_t>(ReadLE32(p)) | (static_cast<uint64_t>(ReadLE32(p + 4)) << 32);
}

bool ParseCentralDirEntry(std::ifstream &ifs, const uint64_t pos_in_central_dir, ZipEntryInfo &entry_info) {
  (void)ifs.seekg(static_cast<int64_t>(pos_in_central_dir), std::ios::beg);
  std::array<char_t, kCdHeaderFixedSize> entry_buff{};
  (void)ifs.read(entry_buff.data(), kCdHeaderFixedSize);

  const uint32_t magic_num = ReadLE32(entry_buff.data());
  GE_ASSERT_TRUE(magic_num == kCdHeaderMagicNum, "Invalid central directory file header, magic = %u", magic_num);

  entry_info.compressed_size = ReadLE32(entry_buff.data() + kCdCompressedSizeOffset);
  entry_info.uncompressed_size = ReadLE32(entry_buff.data() + kCdUncompressedSizeOffset);

  const uint16_t name_len = ReadLE16(entry_buff.data() + kCdFileNameLenOffset);
  const uint16_t extra_len = ReadLE16(entry_buff.data() + kCdExtraLenOffset);
  entry_info.local_file_header_offset = ReadLE32(entry_buff.data() + kCdLocalFileHeaderOffset);

  if (entry_info.compressed_size == MAXU32 || entry_info.uncompressed_size == MAXU32 ||
      entry_info.local_file_header_offset == MAXU32) {
    // Read extra field
    ifs.seekg(name_len, std::ios::cur);
    std::vector<char_t> extra_buf(extra_len);
    ifs.read(extra_buf.data(), extra_len);

    size_t offset = 0;
    while (offset + 4U <= extra_buf.size()) {
      const uint16_t header_id = ReadLE16(extra_buf.data() + offset);
      const uint16_t data_size = ReadLE16(extra_buf.data() + offset + 2U);
      offset += 4U;

      if (header_id == kCdExtraMagicNum) {
        if ((entry_info.uncompressed_size == MAXU32) && (offset + 8U <= extra_buf.size())) {
          entry_info.uncompressed_size = ReadLE64(extra_buf.data() + offset);
          offset += 8U;
        }
        if ((entry_info.compressed_size == MAXU32) && (offset + 8U <= extra_buf.size())) {
          entry_info.compressed_size = ReadLE64(extra_buf.data() + offset);
          offset += 8U;
        }
        if ((entry_info.local_file_header_offset == MAXU32) && (offset + 8U <= extra_buf.size())) {
          entry_info.local_file_header_offset = ReadLE64(extra_buf.data() + offset);
          offset += 8U;
        }
        // Skip reading disk start number
        break;
      } else {
        offset += data_size;
      }
    }
  }
  return true;
}

bool LocateFileDataOffset(std::ifstream &ifs, const uint64_t local_file_header_offset, uint64_t &raw_data_offset) {
  (void)ifs.seekg(static_cast<int64_t>(local_file_header_offset), std::ios::beg);
  std::array<char_t, kLfHeaderFixedSize> header_buff{};
  (void)ifs.read(header_buff.data(), kLfHeaderFixedSize);

  const uint32_t header_magic_num = ReadLE32(header_buff.data());
  GE_ASSERT_TRUE(header_magic_num == kLfHeaderMagicNum, "Invalid local file header, magic = %u", header_magic_num);

  const int64_t name_len = ReadLE16(header_buff.data() + kLfNameLenOffset);
  const int64_t extra_len = ReadLE16(header_buff.data() + kLfExtraLenOffset);
  (void)ifs.seekg(name_len + extra_len, std::ios::cur);

  const auto pos = ifs.tellg();
  GE_ASSERT_TRUE(pos != std::streampos(-1), "Invalid file data offset");
  raw_data_offset = static_cast<uint64_t>(pos);
  return true;
}

}  // namespace
RAIIZipArchive::RAIIZipArchive(const std::string &zip_path) : zip_path_(zip_path) {
  zip_handle_ = unzOpen64(zip_path_.c_str());
  if (zip_handle_ == nullptr) {
    GELOGE(FAILED, "Failed to opn ZIP file: %s", zip_path_.c_str());
  }
}

RAIIZipArchive::~RAIIZipArchive() {
  if (zip_handle_ != nullptr) {
    unzClose(zip_handle_);
  }
}

std::vector<std::string> RAIIZipArchive::ListFiles() const {
  GE_ASSERT_NOTNULL(zip_handle_, "Invalid status of archive [%s]", zip_path_.c_str());

  std::vector<std::string> file_list;
  auto uz_ret = unzGoToFirstFile(zip_handle_);
  GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to go to the first file in the archive, ret = %d", uz_ret);

  do {
    std::vector<char_t> name_buff(kMaxFileNameLength);
    uz_ret = unzGetCurrentFileInfo64(zip_handle_, nullptr, name_buff.data(), name_buff.size(), nullptr, 0, nullptr, 0);
    GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to get the current file information, ret = %d", uz_ret);
    // ignore directory
    const std::string file_name(name_buff.data());
    if (!file_name.empty() && file_name.back() != '/') {
      file_list.emplace_back(file_name);
    }
    uz_ret = unzGoToNextFile(zip_handle_);
  } while (uz_ret == UNZ_OK);

  GE_ASSERT_TRUE(uz_ret == UNZ_END_OF_LIST_OF_FILE, "unzGoToNextFile failed, ret=%d", uz_ret);

  return file_list;
}

bool RAIIZipArchive::ExtractToFile(const std::string &entry_name, const std::string &output_dir) const {
  GE_ASSERT_NOTNULL(zip_handle_, "Invalid status of archive [%s]", zip_path_.c_str());
  GE_ASSERT_TRUE(!output_dir.empty(), "The name of output directory is empty");

  auto uz_ret = unzLocateFile(zip_handle_, entry_name.c_str(), 0);
  GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to locate file [%s], ret = %d", entry_name.c_str(), uz_ret);

  uz_ret = unzOpenCurrentFile(zip_handle_);
  GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to open file [%s], ret = %d", entry_name.c_str(), uz_ret);
  // Close the file in zip opened with unzOpenCurrentFile
  GE_MAKE_GUARD(zipfile_guard, [this]() { (void)unzCloseCurrentFile(zip_handle_); });

  auto output_path = output_dir + "/" + entry_name;
  GE_ASSERT_TRUE(MakeSureDirExists(output_path));
  std::ofstream ofs(output_path, std::ios::binary);
  GE_ASSERT_TRUE(ofs.is_open(), "Failed to open file [%s]", output_path.c_str());

  std::vector<char> buffer(kBufSize);
  size_t total_read = 0;
  int32_t bytes_read = 0;

  while ((bytes_read = unzReadCurrentFile(zip_handle_, buffer.data(), buffer.size())) > 0) {
    ofs.write(buffer.data(), static_cast<std::streamsize>(bytes_read));
    total_read += bytes_read;
  }
  // verify here whether the file has been read correctly to EOF
  GE_ASSERT_TRUE(bytes_read == 0, "Failed to read file [%s], ret = %d", entry_name.c_str(), bytes_read);
  GELOGI("Successfully extract file [%s], total_read = %d bytes", entry_name.c_str(), total_read);

  return true;
}

std::unique_ptr<uint8_t[]> RAIIZipArchive::ExtractToMem(const std::string &entry_name, size_t &buff_size) const {
  GE_ASSERT_NOTNULL(zip_handle_, "Invalid status of archive [%s]", zip_path_.c_str());

  auto uz_ret = unzLocateFile(zip_handle_, entry_name.c_str(), 0);
  GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to locate file [%s], ret = %d", entry_name.c_str(), uz_ret);

  uz_ret = unzOpenCurrentFile(zip_handle_);
  GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to open file [%s], ret = %d", entry_name.c_str(), uz_ret);
  // Close the file in zip opened with unzOpenCurrentFile
  GE_MAKE_GUARD(zipfile_guard, [this]() { (void)unzCloseCurrentFile(zip_handle_); });

  unz_file_info64 file_info{};
  uz_ret = unzGetCurrentFileInfo64(zip_handle_, &file_info, nullptr, 0, nullptr, 0, nullptr, 0);
  GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to get the current file information, ret = %d", uz_ret);
  GE_ASSERT_TRUE(file_info.uncompressed_size > 0);
  buff_size = file_info.uncompressed_size;

  if (file_info.compression_method == Z_NO_COMPRESSION) {
    unz64_file_pos file_pos;
    uz_ret = unzGetFilePos64(zip_handle_, &file_pos);
    GE_ASSERT_TRUE(uz_ret == UNZ_OK, "Failed to get the file pos, ret = %d", uz_ret);
    return FastReadRawDataToMem(entry_name, file_pos.pos_in_zip_directory, buff_size);
  }

  auto buffer = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[buff_size]);
  GE_ASSERT_NOTNULL(buffer, "Failed to allocate buffer, size = %zu", buff_size);
  size_t total_read = 0;
  int32_t bytes_read = 0;
  do {
    const uint32_t remaining = static_cast<uint32_t>(
        std::min<size_t>(buff_size - total_read, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
    bytes_read = unzReadCurrentFile(zip_handle_, buffer.get() + total_read, remaining);

    GE_ASSERT_TRUE(bytes_read >= 0, "Failed to read file [%s], ret = %d", entry_name.c_str(), bytes_read);
    total_read += static_cast<size_t>(bytes_read);
  } while (bytes_read > 0);  // EOF when bytes_read == 0

  GE_ASSERT_TRUE(total_read == buff_size, "Failed to extract file [%s], expected = %zu bytes, actual = %zu bytes",
                 entry_name.c_str(), buff_size, total_read);
  GELOGI("Successfully extract file [%s], total_read = %d bytes", entry_name.c_str(), total_read);

  return buffer;
}

std::unique_ptr<uint8_t[]> RAIIZipArchive::FastReadRawDataToMem(const std::string &entry_name,
                                                                const size_t pos_in_central_dir,
                                                                const size_t buff_size) const {
  GELOGI("Begin to read raw data of entry [%s]", entry_name.c_str());
  std::ifstream ifs(zip_path_.c_str(), std::ifstream::binary);
  GE_ASSERT_TRUE(ifs.is_open(), "Failed to open zip file [%s]", zip_path_.c_str());

  ZipEntryInfo entry_info{};
  GE_ASSERT_TRUE(ParseCentralDirEntry(ifs, pos_in_central_dir, entry_info));
  GE_ASSERT_TRUE(entry_info.compressed_size == entry_info.uncompressed_size,
                 "uncompressed_size and compressed_size must be equal when loading raw data");

  uint64_t raw_data_offset = 0UL;
  GE_ASSERT_TRUE(LocateFileDataOffset(ifs, entry_info.local_file_header_offset, raw_data_offset));

  GE_ASSERT_TRUE(buff_size == entry_info.uncompressed_size);
  auto buffer = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[buff_size]);
  GE_ASSERT_NOTNULL(buffer, "Failed to allocate buffer, size = %zu", buff_size);

  (void)ifs.seekg(static_cast<int64_t>(raw_data_offset), std::ios::beg);
  (void)ifs.read(reinterpret_cast<char_t *>(buffer.get()), static_cast<int64_t>(entry_info.compressed_size));
  GELOGI("Successfully read raw data of entry [%s], size = %zu", entry_name.c_str(), buff_size);

  return buffer;
}

ZipArchiveWriter::ZipArchiveWriter(const std::string &archive_path)
    : archive_path_(archive_path), base_name_(GetBaseName(archive_path)) {
  if (!InitArchive()) {
    GELOGE(FAILED, "Failed to initialize archive [%s]", archive_path.c_str());
  }
}

ZipArchiveWriter::~ZipArchiveWriter() {
  (void)WriteEndOfFile();
}

bool ZipArchiveWriter::WriteFile(const std::string &entry_name, const std::string &src_file_path) {
  GE_ASSERT_TRUE(IsGood(), "Invalid status of archive [%s]", archive_path_.c_str());
  GE_ASSERT_TRUE(!entry_name.empty(), "Entry name cannot be empty");
  const std::string arc_name_with_prefix = base_name_ + "/" + entry_name;
  if (files_written_.count(arc_name_with_prefix)) {
    GELOGW("Duplicate file entry '%s' detected and ignored, src_file_name [%s]", arc_name_with_prefix.c_str(),
           src_file_path.c_str());
    return true;
  }

  std::ifstream fin(src_file_path, std::ios::binary);
  GE_ASSERT_TRUE(fin.is_open(), "Failed to open file [%s]", src_file_path.c_str());
  fin.seekg(0, std::ios::end);
  const auto file_size = fin.tellg();
  fin.seekg(0, std::ios::beg);

  zip_fileinfo file_info;
  int ret = zipOpenNewFileInZip64(zip_handle_, arc_name_with_prefix.c_str(), &file_info, nullptr, 0, nullptr, 0,
                                  nullptr, Z_DEFLATED, Z_DEFAULT_COMPRESSION, 1);
  GE_ASSERT_TRUE(ret == ZIP_OK, "Failed to open zip entry [%s], ret = %d", arc_name_with_prefix.c_str(), ret);
  GE_MAKE_GUARD(close_file_in_zip, [this]() { (void)zipCloseFileInZip(zip_handle_); });

  std::vector<char_t> buffer(kBufSize);
  size_t remaining = static_cast<size_t>(file_size);
  while (remaining > 0) {
    const size_t chunk = remaining > kBufSize ? kBufSize : remaining;
    fin.read(buffer.data(), chunk);
    size_t read_bytes = static_cast<size_t>(fin.gcount());
    GE_ASSERT_TRUE(read_bytes == chunk, "Failed to read from file [%s], expected = %zu bytes, bytes_read = %zu bytes",
                   src_file_path.c_str(), chunk, read_bytes);

    ret = zipWriteInFileInZip(zip_handle_, buffer.data(), static_cast<unsigned>(chunk));
    GE_ASSERT_TRUE(ret == ZIP_OK, "zipWriteInFileInZip failed for [%s], ret = %d, bytes_left = %zu bytes",
                   arc_name_with_prefix.c_str(), ret, remaining);
    remaining -= chunk;
  }
  GELOGI("Successfully written [%s] to archive, file_size = %zu bytes", src_file_path.c_str(), file_size);
  files_written_.insert(arc_name_with_prefix);
  return true;
}

bool ZipArchiveWriter::WriteBytes(const std::string &entry_name, const void *data, const size_t data_size,
                                  const bool compress) {
  GE_ASSERT_TRUE(IsGood(), "Invalid status of archive [%s]", archive_path_.c_str());
  GE_ASSERT_TRUE(!entry_name.empty(), "Entry name cannot be empty");
  GE_ASSERT_NOTNULL(data, "Pointer data is null, arc_name is [%s]", entry_name.c_str());
  GE_ASSERT_TRUE(data_size > 0, "Data size must be greater than zero, arc_name is [%s]", entry_name.c_str());
  const std::string arc_name_with_prefix = base_name_ + "/" + entry_name;
  if (files_written_.count(arc_name_with_prefix) != 0) {
    // File with the same name has already been written (minizip disallows duplicates)
    GELOGW("Duplicate file entry '%s' detected and ignored", arc_name_with_prefix.c_str());
    return true;
  }

  zip_fileinfo file_info{};
  const auto compression_method = compress ? Z_DEFLATED : Z_BINARY;
  const auto compression_level = compress ? Z_DEFAULT_COMPRESSION : Z_NO_COMPRESSION;
  // open file in zip in zip64 mode (the last param = 1 enables zip64)
  auto ret = zipOpenNewFileInZip64(zip_handle_, arc_name_with_prefix.c_str(), &file_info, nullptr, 0, nullptr, 0,
                                   nullptr, compression_method, compression_level, 1);
  GE_ASSERT_TRUE(ret == ZIP_OK, "Failed to open file [%s] in zip, ret = %d", arc_name_with_prefix.c_str(), ret);
  GE_MAKE_GUARD(close_file_in_zip, [this]() { (void)zipCloseFileInZip(zip_handle_); });

  auto pdata = static_cast<const uint8_t *>(data);
  size_t remaining = data_size;
  while (remaining > 0) {
    const auto chunk = remaining > kMaxWriteSize ? kMaxWriteSize : static_cast<uint32_t>(remaining);

    ret = zipWriteInFileInZip(zip_handle_, pdata, chunk);
    GE_ASSERT_TRUE(ret == ZIP_OK, "zipWriteInFileInZip failed for [%s], ret = %d, bytes_left = %zu bytes",
                   arc_name_with_prefix.c_str(), ret, remaining);

    pdata += chunk;
    remaining -= chunk;
  }

  GELOGI("Successfully written [%s] to archive, data_size = %zu bytes", entry_name.c_str(), data_size);
  files_written_.insert(arc_name_with_prefix);
  return true;
}

bool ZipArchiveWriter::WriteEndOfFile() {
  if (IsGood()) {
    GE_MAKE_GUARD(zip_close_guard, [this]() { zip_handle_ = nullptr; });
    return zipClose(zip_handle_, nullptr) == ZIP_OK;
  }
  return false;
}

bool ZipArchiveWriter::InitArchive() {
  GE_ASSERT_TRUE(!base_name_.empty(), "The base_name_ of is empty");
  zip_handle_ = zipOpen64(archive_path_.c_str(), APPEND_STATUS_CREATE);
  GE_ASSERT_NOTNULL(zip_handle_, "Failed to open archive [%s]", archive_path_.c_str());
  return true;
}

}  // namespace ge