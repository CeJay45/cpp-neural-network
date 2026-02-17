#pragma once

#include <iostream>
#include <thread>
#include <chrono>
#include <atomic>

namespace help
{
	class LoadingRunner
	{
	private:
		std::atomic<bool> IsLoading;
		std::string LoadingString = "";

		void Loading()
		{
			while (IsLoading)
			{
				std::cout << LoadingString << "Loading" << std::flush;
				for (size_t i = 1; i < 4; i++)
				{
					std::cout << "." << std::flush;
					std::this_thread::sleep_for(std::chrono::microseconds(200));
				}
				std::cout << "\b\b\b   \b\b\b" << std::flush;
			}
		}

	public:
		LoadingRunner()
			:IsLoading(false)
		{

		}

		void Start()
		{
			if (IsLoading) return;
			IsLoading = true;
			std::thread loadingThread([this]() { Loading();});

		}
		void Stop()
		{
			IsLoading = false;
		}
		void ChangeTextTo(std::string newText)
		{
			LoadingString = newText;
		}

	};
}

