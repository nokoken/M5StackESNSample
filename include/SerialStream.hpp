#ifndef SERIALSTREAM_HPP
#define SERIALSTREAM_HPP
#include <Arduino.h>
#include <streambuf>

class SerialStreamBuf : public std::streambuf{
    protected:
        int_type overflow(int c) override{
            if (c != EOF)
                Serial.write(static_cast<uint8_t>(c));
            return c;
        }

        std::streamsize xsputn(const char* data, std::streamsize size) override{
            const size_t written = Serial.write(
                data,
                static_cast<size_t>(size)
            );
            return static_cast<std::streamsize>(written);
        }
};

#endif